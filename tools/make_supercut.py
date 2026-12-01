"""Render a ~30 s 1080p H.264 supercut of the four simulations for presentations.

    python tools/make_supercut.py [out.mp4] [--preview]

Each sport: orbiting camera, slow motion around impact, red path trail of the
tracked point, live speed (or fingertip height) read-out, and green outlines on
the AprilTags that the real detector finds in that frame. Frames are rendered at
4K and downscaled so the tags stay crisp.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPen  # noqa: E402

from swingtrack.activities import make_camera  # noqa: E402
from swingtrack.detection import TagDetector  # noqa: E402
from swingtrack.renderer import Renderer  # noqa: E402
from swingtrack.simulation import SimSettings, build_scene  # noqa: E402

FPS = 30
OUT_W, OUT_H = 1920, 1080
REN_W, REN_H = 3840, 2160
S = OUT_W / REN_W
FADE = 0.25  # s dip to black at segment boundaries

# key, seconds on screen, (az0, az1) deg, elevation deg, distance m, slow-mo factor at impact
SEGMENTS = [
    ("golf", 7.0, (28, -32), 7, 4.4, 0.18),
    ("baseball", 6.0, (-25, 35), 6, 4.3, 0.18),
    ("pickleball", 6.0, (55, -5), 8, 3.7, 0.2),
    ("toetouch", 6.0, (65, 20), 12, 3.2, None),
]
TITLE_S, END_S = 2.0, 3.0

_app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])


# --------------------------------------------------------------------------- text / drawing helpers
def qt_paint(img, fn):
    """Run fn(QPainter) over a BGR uint8 image in place."""
    img = np.ascontiguousarray(img)
    q = QImage(img.data, img.shape[1], img.shape[0], img.strides[0], QImage.Format_BGR888)
    p = QPainter(q)
    p.setRenderHint(QPainter.Antialiasing)
    p.setRenderHint(QPainter.TextAntialiasing)
    fn(p)
    p.end()
    return img


def font(px, bold=False):
    f = QFont("Segoe UI")
    f.setPixelSize(int(px))
    f.setBold(bold)
    return f


def panel(p, x, y, w, h, alpha=150):
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(15, 18, 22, alpha))
    p.drawRoundedRect(QRectF(x, y, w, h), 14, 14)


def text(p, x, y, s, px, bold=False, color=(255, 255, 255), align=Qt.AlignLeft | Qt.AlignTop, w=1600, h=200):
    p.setFont(font(px, bold))
    p.setPen(QColor(*color))
    p.drawText(QRectF(x, y, w, h), int(align), s)


def lower_third(img, title, sub, readout, legend):
    def fn(p):
        panel(p, 40, OUT_H - 170, 760, 130)
        text(p, 64, OUT_H - 160, title, 44, True)
        text(p, 66, OUT_H - 98, sub, 24, color=(200, 210, 220))
        if readout:
            panel(p, OUT_W - 560, 40, 520, 92)
            text(p, OUT_W - 540, 48, readout[0], 22, color=(190, 200, 210))
            text(p, OUT_W - 540, 74, readout[1], 40, True)
        # legend
        panel(p, OUT_W - 470, OUT_H - 110, 430, 70, 130)
        p.setPen(QPen(QColor(60, 230, 90), 4))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(OUT_W - 450, OUT_H - 94, 18, 18))
        text(p, OUT_W - 422, OUT_H - 101, "AprilTag detected", 22)
        p.setPen(QPen(QColor(235, 60, 50), 5))
        p.drawLine(OUT_W - 452, OUT_H - 58, OUT_W - 430, OUT_H - 58)
        text(p, OUT_W - 422, OUT_H - 72, legend, 22)
    return qt_paint(img, fn)


def fade(img, k):
    return img if k >= 1 else cv2.convertScaleAbs(img, alpha=max(0.0, k))


# --------------------------------------------------------------------------- per-sport rendering
def time_map(act, n_frames, slow):
    """Sim time for each output frame: constant rate, slowed by `slow` around impact."""
    t0, t1 = 0.0, act.duration
    tg = np.linspace(t0, t1, 4000)
    if slow is not None:
        ti = act.t_imp + act.mp.start_delay
        w = np.clip(1 - np.abs(tg - ti) / 0.16, 0, 1)          # tent around impact
        w = w * w * (3 - 2 * w)                                  # smoothstep
        rate = 1 - (1 - slow) * w
    else:
        rate = np.ones_like(tg)
    out_t = np.concatenate([[0], np.cumsum(np.diff(tg) / rate[1:])])
    out_t *= (n_frames - 1) / out_t[-1]
    return np.interp(np.arange(n_frames), out_t, tg)


def render_segment(key, dur, az, el, dist, slow, det, log):
    s = SimSettings(activity=key, width=REN_W, height=REN_H)
    act, _, mounts, fm = build_scene(s)
    n = int(round(dur * FPS))
    ts = time_map(act, n, slow)
    dense_t = np.linspace(0, act.duration, 1500)
    dense_p = act.tracked_point(dense_t)
    frames, still, clean = [], None, None
    for i, t in enumerate(ts):
        u = i / (n - 1)
        a = az[0] + (az[1] - az[0]) * (0.5 - 0.5 * math.cos(math.pi * u))   # ease in/out orbit
        cam = make_camera(act, "Free orbit", REN_W, REN_H, 60.0, (a, el, dist))
        r = Renderer(act, cam, mounts, fm)
        big = r.render_clean(t)
        dets = det.detect(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY))
        img = cv2.resize(big, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
        if i == int(0.3 * FPS):
            clean = img.copy()           # overlay-free frame (title-card background)

        # path trail (last 0.45 s of sim time), fading
        m = (dense_t <= t) & (dense_t >= t - 0.45)
        if m.sum() > 1:
            uv, z = cam.project(dense_p[m])
            uv = uv * S
            ov = img.copy()
            k = len(uv)
            for j in range(1, k):
                if z[j] > 0.1 and z[j - 1] > 0.1:
                    th = 2 + int(5 * j / k)
                    cv2.line(ov, tuple(np.int32(uv[j - 1] * 16)), tuple(np.int32(uv[j] * 16)), (50, 60, 235), th,
                             cv2.LINE_AA, 4)
            cv2.addWeighted(ov, 0.9, img, 0.1, 0, img)
        for d in dets:
            c = np.int32(d.corners * S * 16)
            col = (0, 165, 255) if d.tag_id == 0 else (90, 230, 60)
            cv2.polylines(img, [c], True, col, 2, cv2.LINE_AA, 4)

        # read-out
        if key == "toetouch":
            hgt = float(act.tracked_point([t])[0][2])
            readout = (f"{act.tracked_label} height above floor", f"{hgt * 100:5.1f} cm")
            legend = "fingertip path"
        else:
            p2 = act.tracked_point([t - 0.001, t + 0.001])
            v = float(np.linalg.norm(p2[1] - p2[0]) / 0.002)
            readout = (f"{act.tracked_label} speed", f"{v:4.1f} m/s  ({v * 2.23694:3.0f} mph)")
            legend = f"{act.tracked_label.lower()} path"
        slowmo = slow is not None and abs(t - (act.t_imp + act.mp.start_delay)) < 0.12
        nt = len([d for d in dets if d.tag_id != 0])
        sub = f"{nt} tag{'' if nt == 1 else 's'} tracked this frame" + ("  ·  slow motion" if slowmo else "")
        img = lower_third(img, act.label, sub, readout, legend)

        # dip to black at both ends
        tt = i / FPS
        img = fade(img, min(tt / FADE, (dur - tt) / FADE, 1.0))
        frames.append(img)
        if slow is not None and still is None and t >= act.t_imp + act.mp.start_delay:
            still = (img, act.label)
        if i % 30 == 0:
            log(f"  {key}: frame {i + 1}/{n}")
    if still is None:
        still = (frames[int(n * 0.55)], act.label)
    return frames, still, clean


# --------------------------------------------------------------------------- title & end cards
def title_frames(bg):
    base = cv2.GaussianBlur(bg, (0, 0), 9)
    base = cv2.convertScaleAbs(base, alpha=0.45)
    n = int(TITLE_S * FPS)
    out = []
    for i in range(n):
        def fn(p):
            text(p, 0, OUT_H / 2 - 150, "SwingTrack", 120, True, align=Qt.AlignHCenter | Qt.AlignTop, w=OUT_W)
            text(p, 0, OUT_H / 2 + 5, "AprilTag swing tracking  —  simulation", 40, color=(220, 230, 240),
                 align=Qt.AlignHCenter | Qt.AlignTop, w=OUT_W)
            text(p, 0, OUT_H / 2 + 70, "Golf  ·  Baseball  ·  Pickleball  ·  Toe-touch stretch", 30,
                 color=(170, 200, 230), align=Qt.AlignHCenter | Qt.AlignTop, w=OUT_W)
        img = qt_paint(base.copy(), fn)
        tt = i / FPS
        out.append(fade(img, min(tt / 0.4, (TITLE_S - tt) / FADE, 1.0)))
    return out


def end_frames(stills):
    W2, H2 = OUT_W // 2, OUT_H // 2
    grid = np.zeros((OUT_H, OUT_W, 3), np.uint8)
    for k, (im, _) in enumerate(stills[:4]):
        y, x = divmod(k, 2)
        grid[y * H2:(y + 1) * H2, x * W2:(x + 1) * W2] = cv2.resize(im, (W2, H2), interpolation=cv2.INTER_AREA)
    grid = cv2.convertScaleAbs(grid, alpha=0.55)
    cv2.line(grid, (W2, 0), (W2, OUT_H), (20, 20, 20), 4)
    cv2.line(grid, (0, H2), (OUT_W, H2), (20, 20, 20), 4)
    n = int(END_S * FPS)
    out = []
    for i in range(n):
        def fn(p):
            panel(p, OUT_W / 2 - 620, OUT_H / 2 - 110, 1240, 220, 200)
            text(p, 0, OUT_H / 2 - 95, "SwingTrack", 76, True, align=Qt.AlignHCenter | Qt.AlignTop, w=OUT_W)
            text(p, 0, OUT_H / 2 + 5, "Rendered tags  →  real AprilTag detector  →  swing speed, path & plane",
                 30, color=(220, 230, 240), align=Qt.AlignHCenter | Qt.AlignTop, w=OUT_W)
            text(p, 0, OUT_H / 2 + 50, "Same pipeline runs on real phone video", 26, color=(170, 200, 230),
                 align=Qt.AlignHCenter | Qt.AlignTop, w=OUT_W)
        img = qt_paint(grid.copy(), fn)
        tt = i / FPS
        out.append(fade(img, min(tt / FADE, (END_S - tt) / 0.5, 1.0)))
    return out


# --------------------------------------------------------------------------- main
def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(args[0]) if args else ROOT / "media" / "SwingTrack_supercut.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(m, flush=True)
    det = TagDetector(decimate=2.0, threads=4)
    t_start = time.perf_counter()
    segs, stills, cleans = [], [], []
    for key, dur, az, el, dist, slow in SEGMENTS:
        log(f"rendering {key} ({dur:.0f} s)")
        f, st, cl = render_segment(key, dur, az, el, dist, slow, det, log)
        segs.append(f)
        cleans.append(cl)
        stills.append(st)
    frames = title_frames(cleans[0]) + [f for s in segs for f in s] + end_frames(stills)

    import imageio_ffmpeg
    w = imageio_ffmpeg.write_frames(str(out), (OUT_W, OUT_H), fps=FPS, codec="libx264", pix_fmt_in="bgr24",
                                    output_params=["-crf", "18", "-preset", "slow", "-movflags", "+faststart"],
                                    macro_block_size=8)
    w.send(None)
    for f in frames:
        w.send(np.ascontiguousarray(f).tobytes())
    w.close()
    log(f"wrote {out}  ({len(frames) / FPS:.1f} s, {len(frames)} frames) in {time.perf_counter() - t_start:.0f} s")
    if "--preview" in sys.argv:
        idx = [int(i * len(frames) / 8) + 10 for i in range(8)]
        sheet = np.vstack([np.hstack([cv2.resize(frames[i], (640, 360)) for i in idx[r * 4:(r + 1) * 4]])
                           for r in range(2)])
        cv2.imwrite(str(out.with_suffix(".preview.jpg")), sheet)


if __name__ == "__main__":
    main()
