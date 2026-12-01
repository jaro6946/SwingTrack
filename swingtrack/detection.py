"""AprilTag detection and rigid-body pose estimation (shared by simulation and
real video - the simulation runs exactly this code on its rendered frames)."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import apply_T, inv_T, make_T, rot_angle_between, rotation_mean
from .tags import FAMILY_OFFSET, TagMount, family_of, tag_local_corners

IPPE_ORDER = [1, 0, 3, 2]      # detector corner order -> IPPE_SQUARE order


@dataclass
class Detection:
    tag_id: int
    corners: np.ndarray        # 4x2, detector order (see tags.DET_CORNER_SIGNS)
    margin: float = 0.0


class TagDetector:
    def __init__(self, decimate: float = 1.0, threads: int = 1, min_margin: float = 15.0,
                 families=("tag36h11",)):
        """families: AprilTag families to look for. IDs of families other than
        tag36h11 are returned with an offset (see tags.FAMILY_OFFSET)."""
        self.min_margin = min_margin
        self.families = tuple(families)
        self.backend = "pupil_apriltags"
        try:
            from pupil_apriltags import Detector
            self._det = Detector(families=" ".join(self.families), nthreads=threads, quad_decimate=decimate,
                                 quad_sigma=0.0, refine_edges=1, decode_sharpening=0.25)
        except Exception:                                   # pragma: no cover - fallback
            self.backend = "opencv_aruco"
            d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
            p = cv2.aruco.DetectorParameters()
            p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
            self._det = cv2.aruco.ArucoDetector(d, p)

    def detect(self, gray, offset=(0, 0)) -> list[Detection]:
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        out = []
        off = np.asarray(offset, float)
        if self.backend == "pupil_apriltags":
            for r in self._det.detect(gray):
                if r.hamming > 1 or r.decision_margin < self.min_margin:
                    continue
                # pupil_apriltags uses pixel-edge coordinates; OpenCV (K, solvePnP) uses pixel centres
                fam = r.tag_family.decode() if isinstance(r.tag_family, bytes) else str(r.tag_family)
                gid = FAMILY_OFFSET.get(fam, 0) + int(r.tag_id)
                out.append(Detection(gid, np.asarray(r.corners, float) - 0.5 + off, float(r.decision_margin)))
        else:
            corners, ids, _ = self._det.detectMarkers(gray)
            if ids is not None:
                for c, i in zip(corners, ids.ravel()):
                    out.append(Detection(int(i), c.reshape(4, 2)[[1, 0, 3, 2]].astype(float) + off, 50.0))
        return out


@dataclass
class PoseEstimate:
    T_cam_body: np.ndarray
    rms: float
    tag_ids: list
    hyps: list = field(default_factory=list)     # [(T_cam_body, rms)] alternatives


def _rt_to_T(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    return make_T(R, np.asarray(tvec, float).ravel())


def _T_to_rt(T):
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    return rvec, T[:3, 3].reshape(3, 1).copy()


def reproj_rms(T_cam_body, obj, img, K, dist):
    rvec, tvec = _T_to_rt(T_cam_body)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    return float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, 1))))


class RigidBodyTracker:
    """Estimates the pose of one tagged rigid body from the visible tags."""

    MAX_VIEW_ANGLE = np.radians(75)     # tags seen more edge-on than this are unreliable

    def __init__(self, mounts: list[TagMount], K, dist=None, max_rms=3.0):
        self.mounts = {m.tag_id: m for m in mounts}
        self.K = np.asarray(K, float)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, float)
        self.max_rms = max_rms
        self.prev_R = None
        self.prev_age = 999
        self._corners_body = {m.tag_id: m.corners_body() for m in mounts}
        self._T_body_tag = {m.tag_id: m.T_body_tag() for m in mounts}

    def reset(self):
        self.prev_R = None
        self.prev_age = 999

    def _ippe(self, det: Detection, size):
        obj = tag_local_corners(size)[IPPE_ORDER].astype(np.float64)
        img = det.corners[IPPE_ORDER].astype(np.float64)
        try:
            n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        except cv2.error:
            return []
        out = []
        for k in range(n):
            T = _rt_to_T(rvecs[k], tvecs[k])
            if T[2, 3] <= 0:
                continue
            out.append((T, float(np.ravel(errs)[k]) if errs is not None else 0.0))
        return out

    def estimate(self, dets: list[Detection]) -> PoseEstimate | None:
        ds = [d for d in dets if d.tag_id in self.mounts]
        self.prev_age += 1
        if not ds:
            return None
        obj = np.concatenate([self._corners_body[d.tag_id] for d in ds]).astype(np.float64)
        img = np.concatenate([d.corners for d in ds]).astype(np.float64)

        cands = []
        for d in ds:
            m = self.mounts[d.tag_id]
            for T_cam_tag, _ in self._ippe(d, m.size):
                cands.append(T_cam_tag @ inv_T(self._T_body_tag[d.tag_id]))
        if not cands:
            return None
        scored = sorted(((reproj_rms(T, obj, img, self.K, self.dist), i) for i, T in enumerate(cands)))
        # keep distinct hypotheses (planar-tag pose ambiguity), refine each
        hyps = []
        for e, i in scored:
            T = cands[i]
            if any(rot_angle_between(T[:3, :3], H[:3, :3]) < np.radians(4) for H, _ in hyps):
                continue
            if len(ds) > 1:
                rvec, tvec = _T_to_rt(T)
                try:
                    rvec, tvec = cv2.solvePnPRefineLM(obj, img, self.K, self.dist, rvec, tvec)
                    T = _rt_to_T(rvec, tvec)
                    e = reproj_rms(T, obj, img, self.K, self.dist)
                except cv2.error:
                    pass
            if T[2, 3] > 0 and e <= self.max_rms:
                hyps.append((T, e))
            if len(hyps) >= 4:
                break
        if not hyps:
            return None
        hyps.sort(key=lambda h: h[1])
        # grazing-angle check on the best hypothesis: drop tags seen nearly edge-on
        T0 = hyps[0][0]
        graze = []
        for d in ds:
            Tt = T0 @ self._T_body_tag[d.tag_id]
            n = Tt[:3, 2]
            ray = -Tt[:3, 3] / max(np.linalg.norm(Tt[:3, 3]), 1e-9)
            if np.dot(n, ray) < np.cos(self.MAX_VIEW_ANGLE):
                graze.append(d.tag_id)
        if graze:
            rest = [d for d in ds if d.tag_id not in graze]
            if not rest:
                return None
            self.prev_age -= 1
            return self.estimate(rest)
        best, best_err = hyps[0]
        self.prev_R = best[:3, :3].copy()
        self.prev_age = 0
        return PoseEstimate(best, best_err, [d.tag_id for d in ds], hyps)


def choose_hypotheses(records, sigma_px=0.35, sigma_rot_deg=15.0):
    """Viterbi over frames: pick one pose hypothesis per frame minimising
    reprojection penalty + frame-to-frame rotation change.  Resolves the
    planar-tag flip ambiguity whenever any frame in a run is unambiguous."""
    idx = [i for i, r in enumerate(records) if r.body is not None and r.body.hyps]
    if not idx:
        return
    sr = np.radians(sigma_rot_deg)
    runs, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] <= 4:
            cur.append(i)
        else:
            runs.append(cur)
            cur = [i]
    runs.append(cur)
    for run in runs:
        H = [records[i].body.hyps for i in run]
        unary = []
        for hs in H:
            emin = min(e for _, e in hs)
            unary.append(np.array([(e * e - emin * emin) / sigma_px ** 2 for _, e in hs]))
        cost = unary[0].copy()
        back = []
        for k in range(1, len(run)):
            gap = run[k] - run[k - 1]
            prev, curh = H[k - 1], H[k]
            pair = np.array([[(rot_angle_between(a[:3, :3], b[:3, :3]) / (sr * gap)) ** 2 for a, _ in prev]
                             for b, _ in curh])                      # cur x prev
            tot = pair + cost[None, :]
            bi = np.argmin(tot, axis=1)
            cost = tot[np.arange(len(curh)), bi] + unary[k]
            back.append(bi)
        j = int(np.argmin(cost))
        for k in range(len(run) - 1, -1, -1):
            T, e = H[k][j]
            b = records[run[k]].body
            b.T_cam_body, b.rms = T, e
            if k > 0:
                j = int(back[k - 1][j])


@dataclass
class FrameRecord:
    t: float
    detections: list
    body: PoseEstimate | None
    floor: PoseEstimate | None


@dataclass
class TrackResult:
    times: np.ndarray
    points: np.ndarray            # Nx3 tracked point in analysis/world frame (NaN = missing)
    rotations: np.ndarray         # Nx3x3 body orientation (NaN = missing)
    n_tags: np.ndarray            # tags used per frame
    rms: np.ndarray               # reprojection rms per frame (NaN = missing)
    frame_ref: str                # "floor tag" / "camera (surveyed)" / "camera (level assumption)"
    T_world_cam: np.ndarray
    records: list = field(default_factory=list)

    @property
    def detection_rate(self):
        return float(np.mean(np.isfinite(self.points[:, 0]))) if len(self.points) else 0.0


class FrameProcessor:
    """Feed frames one at a time, then call finalize().

    Detection strategy (like a real-time tracker): a fast full-frame pass
    (decimated) finds tags anywhere; a full-resolution pass inside a region of
    interest around where the equipment was last seen finds small / distant
    tags with best corner accuracy."""

    ROI_MARGIN = 160

    def __init__(self, body_mounts, K, dist=None, floor_mount: TagMount | None = None, detector=None):
        self.detector = detector
        self._global_dec = None
        ids = [m.tag_id for m in body_mounts] + ([floor_mount.tag_id] if floor_mount is not None else [])
        self.families = tuple(sorted({family_of(i) for i in ids} or {"tag36h11"}))
        self.fine = TagDetector(decimate=1.0, families=self.families)
        self.K = np.asarray(K, float)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, float)
        self.body = RigidBodyTracker(body_mounts, K, dist)
        self.body_mounts = list(body_mounts)
        self.floor = RigidBodyTracker([floor_mount], K, dist) if floor_mount is not None else None
        self.records: list[FrameRecord] = []
        self._roi_src = None      # (T_cam_body, age)

    def _roi(self, shape):
        if self._roi_src is None or self._roi_src[1] > 4 or not self.body_mounts:
            return None
        T = self._roi_src[0]
        pts = np.concatenate([m.plate_body() for m in self.body_mounts])
        Pc = pts @ T[:3, :3].T + T[:3, 3]
        if np.any(Pc[:, 2] <= 0.05):
            return None
        uv = (Pc[:, :2] / Pc[:, 2:3]) * [self.K[0, 0], self.K[1, 1]] + [self.K[0, 2], self.K[1, 2]]
        H, W = shape[:2]
        m = self.ROI_MARGIN * (1 + self._roi_src[1])
        x0, y0 = np.floor(uv.min(0) - m).astype(int)
        x1, y1 = np.ceil(uv.max(0) + m).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, W), min(y1, H)
        if x1 - x0 < 16 or y1 - y0 < 16 or (x1 - x0) * (y1 - y0) > 0.45 * W * H:
            return None
        return x0, y0, x1, y1

    def detect(self, gray):
        if self.detector is None:
            # coarse full-frame pass: decimate more on big frames (the ROI pass restores accuracy)
            self.detector = TagDetector(decimate=float(max(1.5, round(gray.shape[1] / 1280 * 2) / 2)),
                                        families=self.families)
        dets = {d.tag_id: d for d in self.detector.detect(gray)}
        roi = self._roi(gray.shape)
        if roi is not None:
            x0, y0, x1, y1 = roi
            for d in self.fine.detect(np.ascontiguousarray(gray[y0:y1, x0:x1]), (x0, y0)):
                dets[d.tag_id] = d          # full-resolution result wins
        return list(dets.values())

    def process(self, image, t):
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        dets = self.detect(image)
        body = self.body.estimate(dets)
        if body is not None:
            self._roi_src = (body.T_cam_body, 0)
        elif self._roi_src is not None:
            self._roi_src = (self._roi_src[0], self._roi_src[1] + 1)
        floor = None
        if self.floor is not None:
            self.floor.reset()          # floor tag is static; avoid continuity bias
            floor = self.floor.estimate(dets)
        rec = FrameRecord(t, dets, body, floor)
        self.records.append(rec)
        return rec

    def floor_T_cam(self):
        """Static floor tag: pick the pose hypothesis supported by the most
        frames (resolves the flip ambiguity), then average -> T_cam_floor."""
        frames = [r.floor.hyps or [(r.floor.T_cam_body, r.floor.rms)] for r in self.records if r.floor is not None]
        if not frames:
            return None
        allh = [h for hs in frames for h in hs]
        thr = np.radians(5)
        best, best_score = None, None
        for T, e in allh[:400]:
            sup = sum(1 for hs in frames if any(rot_angle_between(T[:3, :3], H[:3, :3]) < thr for H, _ in hs))
            score = (sup, -e)
            if best_score is None or score > best_score:
                best, best_score = T, score
        sel = []
        for hs in frames:
            near = [(H, e) for H, e in hs if rot_angle_between(best[:3, :3], H[:3, :3]) < thr]
            if near:
                sel.append(min(near, key=lambda h: h[1])[0])
        Ts = np.array(sel)
        return make_T(rotation_mean(Ts[:, :3, :3]), np.median(Ts[:, :3, 3], axis=0))

    def finalize(self, tracked_point_body, T_world_cam_fallback, frame_ref_fallback,
                 T_world_floor=None):
        """Express the tracked point in the analysis frame.

        If the floor tag was seen, the analysis frame is the floor tag frame
        (mapped through T_world_floor when known, e.g. in simulation)."""
        choose_hypotheses(self.records)
        T_cam_floor = self.floor_T_cam() if self.floor is not None else None
        if T_cam_floor is not None:
            T_floor_cam = inv_T(T_cam_floor)
            T_wf = np.eye(4) if T_world_floor is None else T_world_floor
            T_world_cam = T_wf @ T_floor_cam
            ref = "floor tag"
        else:
            T_world_cam = T_world_cam_fallback
            ref = frame_ref_fallback
        n = len(self.records)
        times = np.array([r.t for r in self.records], float)
        pts = np.full((n, 3), np.nan)
        rots = np.full((n, 3, 3), np.nan)
        ntag = np.zeros(n, int)
        rms = np.full(n, np.nan)
        tp = np.asarray(tracked_point_body, float)
        for i, r in enumerate(self.records):
            if r.body is None:
                continue
            T = T_world_cam @ r.body.T_cam_body
            pts[i] = apply_T(T, tp[None])[0]
            rots[i] = T[:3, :3]
            ntag[i] = len(r.body.tag_ids)
            rms[i] = r.body.rms
        return TrackResult(times, pts, rots, ntag, rms, ref, T_world_cam, self.records)
