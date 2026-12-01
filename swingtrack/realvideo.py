"""Real (single camera) video processing - same detector / pose / analysis as
the simulation."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import cv2
import numpy as np

from .activities import make_activity
from .analysis import analyze
from .calibration import CameraProfile, fov_intrinsics
from .detection import FrameProcessor
from .geometry import make_T
from .tags import floor_mount, global_tag_id


@dataclass
class RealSettings:
    activity: str = "golf"
    profile: CameraProfile | None = None     # None -> FOV estimate
    hfov: float = 65.0
    capture_fps: float = 0.0                 # 0 -> use the file's fps
    target_side: str = "right"               # target direction in the image if no floor tag: right|left|away|toward
    enabled_tags: dict = field(default_factory=dict)
    tag_sizes: dict = field(default_factory=dict)
    floor_tag: bool = True
    floor_size: float = 0.15
    toe_offset: float = 0.10                 # floor-tag centre to toe line (m)
    t_start: float = 0.0
    t_end: float = 0.0                       # 0 -> end of video
    smooth_ms: float = 30.0
    store_width: int = 1280                  # frames kept for playback are downscaled to this
    # Single tag that is physically on the equipment instead of the app layout:
    # (family, id, black-square size in m). It is placed at the activity's primary
    # mount (e.g. pickleball: centre of the front face).
    custom_tag: tuple | None = None


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    n_frames: int

    @property
    def duration(self):
        return self.n_frames / self.fps if self.fps else 0.0


def probe(path) -> VideoInfo:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    info = VideoInfo(path, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                     float(cap.get(cv2.CAP_PROP_FPS) or 30.0), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return info


def read_frame(path, index):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, f = cap.read()
    cap.release()
    return f if ok else None


def level_camera_T_world_cam(target_side="right"):
    """No floor tag: assume the camera is level and square to the target line.
    World x = target direction (+/- camera x), z = up (-camera y)."""
    X = {"right": [1.0, 0, 0], "left": [-1.0, 0, 0], "away": [0, 0, 1.0], "toward": [0, 0, -1.0]}[target_side]
    X = np.array(X, float)
    Z = np.array([0, -1.0, 0])
    Y = np.cross(Z, X)
    R_cam_world = np.column_stack([X, Y, Z])        # world axes in camera coords
    return make_T(R_cam_world.T, np.zeros(3))      # T_world_cam


@dataclass
class RealResult:
    settings: RealSettings
    info: VideoInfo
    activity: object
    K: np.ndarray
    dist: np.ndarray
    track: object
    meas: object
    frames: list
    frame_scale: float
    kind: str


def enabled_mounts(act, s):
    if s.custom_tag:
        fam, tid, size = s.custom_tag
        m = copy.copy(act.body_def.mounts[0])
        m.tag_id = global_tag_id(fam, tid)
        m.size = float(size)
        m.name = f"{fam} ID {tid} ({m.name})"
        return [m]
    out = []
    for m in act.body_def.mounts:
        if s.enabled_tags.get(m.tag_id, m.default_on):
            m2 = copy.copy(m)
            if m.tag_id in s.tag_sizes:
                m2.size = float(s.tag_sizes[m.tag_id])
            out.append(m2)
    return out


def process_video(path, s: RealSettings, progress=None, cancelled=None) -> RealResult:
    info = probe(path)
    act = make_activity(s.activity)
    if s.profile is not None:
        K = s.profile.scaled_to(info.width, info.height)
        dist = np.asarray(s.profile.dist, float)
    else:
        K = fov_intrinsics(info.width, info.height, s.hfov)
        dist = np.zeros(5)
    mounts = enabled_mounts(act, s)
    fm = floor_mount(s.floor_size) if s.floor_tag else None
    proc = FrameProcessor(mounts, K, dist, fm)
    fps = s.capture_fps if s.capture_fps > 0 else info.fps
    i0 = int(max(0, s.t_start) * info.fps)
    i1 = int(s.t_end * info.fps) if s.t_end > 0 else info.n_frames
    i1 = min(max(i1, i0 + 1), info.n_frames if info.n_frames > 0 else i1)
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    scale = min(1.0, s.store_width / max(info.width, 1))
    frames = []
    i = i0
    while i < i1:
        if cancelled and cancelled():
            break
        ok, frame = cap.read()
        if not ok:
            break
        t = (i - i0) / fps
        proc.process(frame, t)
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        frames.append(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])[1])
        i += 1
        if progress and (i - i0) % 3 == 0:
            progress(i - i0, i1 - i0)
    cap.release()
    track = proc.finalize(act.body_def.tracked_point, level_camera_T_world_cam(s.target_side),
                          "camera (level assumption)", None)
    kind = "swing" if act.is_swing else "toetouch"
    if kind == "swing":
        low = fps < 100
        meas = analyze(kind, track.times, track.points, s.smooth_ms, max_gap_ms=350.0 if low else 40.0)
        if low:
            meas.message = (f"Low frame rate ({fps:.0f} fps): the fastest part of the swing is blurred and "
                            "bridged with a spline - speeds are estimates. Film at 240 fps for real numbers. "
                            + (meas.message or ""))
    else:
        if track.frame_ref == "floor tag":
            meas = analyze(kind, track.times, track.points, s.smooth_ms, toe_y=s.toe_offset, floor_z=0.0)
        else:
            meas = analyze(kind, track.times, track.points, s.smooth_ms, toe_y=None,
                           floor_z=float(np.nanmin(track.points[:, 2])) if np.isfinite(track.points).any() else 0.0)
            meas.message = ("No floor tag seen: heights are relative to the lowest point reached, "
                            "and reach past the toes cannot be measured.")
    return RealResult(s, info, act, K, dist, track, meas, frames, scale, kind)
