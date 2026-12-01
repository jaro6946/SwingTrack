"""Camera calibration (checkerboard video -> intrinsics) and profiles."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import cv2
import numpy as np

PROFILE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "camera_profiles")


@dataclass
class CameraProfile:
    name: str
    width: int
    height: int
    K: np.ndarray
    dist: np.ndarray
    rms: float = float("nan")
    n_frames: int = 0
    notes: str = ""

    def scaled_to(self, width, height):
        """Same lens at a different (proportional) resolution."""
        if (width, height) == (self.width, self.height):
            return self.K.copy()
        K = self.K.copy()
        K[0] *= width / self.width
        K[1] *= height / self.height
        return K

    def to_json(self):
        return dict(name=self.name, width=self.width, height=self.height, K=self.K.tolist(),
                    dist=np.ravel(self.dist).tolist(), rms=self.rms, n_frames=self.n_frames, notes=self.notes)

    @classmethod
    def from_json(cls, d):
        return cls(d["name"], int(d["width"]), int(d["height"]), np.array(d["K"], float),
                   np.array(d["dist"], float), float(d.get("rms", float("nan"))), int(d.get("n_frames", 0)),
                   d.get("notes", ""))


def fov_intrinsics(width, height, hfov_deg):
    f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    return np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]])


def list_profiles():
    os.makedirs(PROFILE_DIR, exist_ok=True)
    out = []
    for fn in sorted(os.listdir(PROFILE_DIR)):
        if fn.lower().endswith(".json"):
            try:
                with open(os.path.join(PROFILE_DIR, fn)) as f:
                    out.append(CameraProfile.from_json(json.load(f)))
            except Exception:
                pass
    return out


def save_profile(p: CameraProfile):
    os.makedirs(PROFILE_DIR, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_ " else "_" for c in p.name).strip() or "camera"
    path = os.path.join(PROFILE_DIR, safe + ".json")
    with open(path, "w") as f:
        json.dump(p.to_json(), f, indent=2)
    return path


# --------------------------------------------------------------------------- target
def checkerboard_image(cols=10, rows=7, square_mm=25.0, dpi=300, margin_mm=10.0):
    """Printable checkerboard with `cols` x `rows` squares (inner corners = cols-1 x rows-1)."""
    px_per_mm = dpi / 25.4
    sq = int(round(square_mm * px_per_mm))
    m = int(round(margin_mm * px_per_mm))
    W, H = cols * sq + 2 * m, rows * sq + 2 * m
    img = np.full((H + int(8 * px_per_mm), W), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                img[m + r * sq:m + (r + 1) * sq, m + c * sq:m + (c + 1) * sq] = 0
    txt = f"{cols}x{rows} squares, {square_mm:g} mm  (inner corners {cols - 1}x{rows - 1}) - print at 100% scale, measure a square to verify"
    cv2.putText(img, txt, (m, H + int(5 * px_per_mm)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * dpi / 300, 0, 2, cv2.LINE_AA)
    return img


def save_checkerboard_pdf(path, cols=10, rows=7, square_mm=25.0):
    """Exact-size PDF (US Letter landscape) using matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_pdf import FigureCanvasPdf
    W_in, H_in = 11.0, 8.5
    fig = Figure(figsize=(W_in, H_in))
    FigureCanvasPdf(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_in * 25.4)
    ax.set_ylim(0, H_in * 25.4)
    ax.axis("off")
    bw, bh = cols * square_mm, rows * square_mm
    if bw > W_in * 25.4 - 20 or bh > H_in * 25.4 - 25:
        raise ValueError("Board does not fit on a Letter page - use smaller squares or fewer of them.")
    x0 = (W_in * 25.4 - bw) / 2
    y0 = (H_in * 25.4 - bh) / 2 + 5
    from matplotlib.patches import Rectangle
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                ax.add_patch(Rectangle((x0 + c * square_mm, y0 + (rows - 1 - r) * square_mm), square_mm, square_mm,
                                       color="black", lw=0))
    ax.text(x0, y0 - 8, f"{cols} x {rows} squares, {square_mm:g} mm each (inner corners {cols - 1} x {rows - 1}). "
                        f"Print at 100% / 'actual size' and check one square with a ruler.", fontsize=9)
    fig.savefig(path)


# --------------------------------------------------------------------------- calibrate
def find_board_frames(video_path, inner=(9, 6), max_scan=300, progress=None, cancelled=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open {video_path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    step = max(1, n // max_scan)
    found = []
    size = None
    i = 0
    while True:
        if cancelled and cancelled():
            break
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                size = gray.shape[::-1]
                sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
                ret, corners = cv2.findChessboardCornersSB(gray, inner, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
                if ret:
                    found.append((i, corners.reshape(-1, 2).astype(np.float32), sharp))
            if progress:
                progress(i + 1, n)
        i += 1
    cap.release()
    return found, size


def select_diverse(found, size, k=40):
    """Prefer sharp frames spread over image position, scale and tilt."""
    if len(found) <= k:
        return found
    W, H = size
    feats = []
    for _, c, sh in found:
        ctr = c.mean(0) / [W, H]
        span = (c.max(0) - c.min(0)) / [W, H]
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull) / (W * H)
        feats.append([ctr[0], ctr[1], span[0], span[1], area * 3])
    feats = np.array(feats)
    sharp = np.array([f[2] for f in found])
    chosen = [int(np.argmax(sharp))]
    while len(chosen) < k:
        d = np.min(np.linalg.norm(feats[:, None] - feats[chosen][None], axis=2), axis=1)
        d = d * (0.5 + 0.5 * sharp / sharp.max())
        d[chosen] = -1
        chosen.append(int(np.argmax(d)))
    return [found[i] for i in chosen]


def calibrate(found, size, inner, square_m):
    objp = np.zeros((inner[0] * inner[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:inner[0], 0:inner[1]].T.reshape(-1, 2) * square_m
    obj = [objp] * len(found)
    img = [c for _, c, _ in found]
    flags = cv2.CALIB_RATIONAL_MODEL * 0
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img, size, None, None, flags=flags)
    # per-view errors
    per = []
    for o, i, rv, tv in zip(obj, img, rvecs, tvecs):
        p, _ = cv2.projectPoints(o, rv, tv, K, dist)
        per.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - i) ** 2, 1)))))
    return float(rms), K, dist.ravel(), per


def calibrate_video(video_path, cols, rows, square_mm, progress=None, cancelled=None, k=40):
    inner = (cols - 1, rows - 1)
    found, size = find_board_frames(video_path, inner, progress=progress, cancelled=cancelled)
    if len(found) < 8:
        raise RuntimeError(f"Only found the checkerboard in {len(found)} frames (need >= 8). "
                           "Check the square count, lighting and focus.")
    sel = select_diverse(found, size, k)
    rms, K, dist, per = calibrate(sel, size, inner, square_mm / 1000)
    # drop worst 10 % and recalibrate
    if len(sel) > 15:
        keep = np.argsort(per)[: int(len(per) * 0.9)]
        sel = [sel[i] for i in keep]
        rms, K, dist, per = calibrate(sel, size, inner, square_mm / 1000)
    return dict(rms=rms, K=K, dist=dist, size=size, n_found=len(found), n_used=len(sel),
                frames=[f[0] for f in sel])
