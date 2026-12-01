"""Supercut of real swings: tracked video (slow motion, overlays) followed by the
app's Analysis page for each swing.

    python tools/make_real_supercut.py [out.mp4]

Edit SWINGS below to choose clips (from real_videos/swings, see swings.csv).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from PySide6.QtWidgets import QApplication  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

import make_supercut as MS  # noqa: E402  (text / panel / fade helpers)
from PySide6.QtCore import Qt  # noqa: E402

from swingtrack.calibration import list_profiles  # noqa: E402
from swingtrack.geometry import inv_T  # noqa: E402
from swingtrack.gui.analysis_page import AnalysisPage  # noqa: E402
from swingtrack.realvideo import RealSettings, process_video  # noqa: E402

FPS = 30
W, H = 1920, 1080
SLOW = 2            # each source frame shown twice -> half speed
RESULTS_S = 6.5     # Analysis page time per swing
TITLE_S, END_S = 2.5, 2.5

# clip, person label, seconds of the clip to show (start, end; None = whole clip)
SWINGS = [
    ("Motion_8_swing01.mp4", "Person A", (0.3, 2.07)),
    ("Motion_8_swing05.mp4", "Person B", (0.3, 2.2)),
    ("Motion_8_swing09.mp4", "Person C", (0.3, 2.3)),
]
CLIPS = ROOT / "real_videos" / "swings"


def analyse(clip):
    prof = next(p for p in list_profiles() if "Motion_5" in p.name)
    s = RealSettings(activity="pickleball", profile=prof, floor_tag=False, custom_tag=("tag25h9", 0, 0.15),
                     target_side="away")
    return process_video(str(CLIPS / clip), s)


def project(r, P):
    T = inv_T(r.track.T_world_cam)
    Pc = P @ T[:3, :3].T + T[:3, 3]
    uv = np.full((len(P), 2), np.nan)
    ok = np.isfinite(Pc[:, 0]) & (Pc[:, 2] > 0.05)
    if ok.any():
        pts, _ = cv2.projectPoints(Pc[ok], np.zeros(3), np.zeros(3), r.K, r.dist)
        uv[ok] = pts.reshape(-1, 2)
    return uv


def tracking_frames(r, person, window):
    cap = cv2.VideoCapture(str(r.info.path))
    src = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        src.append(im)
    cap.release()
    m = r.meas
    uv = project(r, m.pos)
    sc = W / r.info.width
    t = r.track.times
    i0 = int(window[0] * FPS) if window else 0
    i1 = min(len(src), int(window[1] * FPS)) if window else len(src)
    peak = np.nanmax(m.speed) if np.isfinite(m.speed).any() else np.nan
    out = []
    for i in range(i0, i1):
        img = cv2.resize(src[i], (W, H), interpolation=cv2.INTER_CUBIC)
        # path trail (smoothed / gap-bridged estimate), last 0.7 s
        a = max(0, i - int(0.7 * FPS))
        tr = uv[a:i + 1] * sc
        ov = img.copy()
        for k in range(1, len(tr)):
            if np.all(np.isfinite(tr[k - 1])) and np.all(np.isfinite(tr[k])):
                th = 3 + int(6 * k / len(tr))
                cv2.line(ov, tuple(np.int32(tr[k - 1] * 16)), tuple(np.int32(tr[k] * 16)), (50, 60, 240), th,
                         cv2.LINE_AA, 4)
        if len(tr) and np.all(np.isfinite(tr[-1])):
            cv2.circle(ov, tuple(np.int32(tr[-1] * 16)), 11 * 16, (50, 60, 240), 3, cv2.LINE_AA, 4)
        cv2.addWeighted(ov, 0.9, img, 0.1, 0, img)
        rec = r.track.records[i] if i < len(r.track.records) else None
        if rec is not None:
            for d in rec.detections:
                if rec.body is not None and d.tag_id in rec.body.tag_ids:
                    c = np.int32(d.corners * sc * 16)
                    cv2.polylines(img, [c], True, (70, 235, 70), 4, cv2.LINE_AA, 4)
        sp = m.speed[i] if i < len(m.speed) else np.nan
        tracked = rec is not None and rec.body is not None
        reading = (f"{sp:4.1f} m/s  ({sp * 2.23694:3.0f} mph)" if np.isfinite(sp) else "—")

        def fn(p, sp=sp, tracked=tracked, reading=reading):
            MS.panel(p, W - 600, 40, 560, 140)
            MS.text(p, W - 580, 50, "Paddle speed (estimate)", 24, color=(190, 200, 210))
            MS.text(p, W - 580, 80, reading, 44, True)
            MS.text(p, W - 580, 140, f"swing peak {peak:.1f} m/s ({peak * 2.23694:.0f} mph)", 22,
                    color=(170, 200, 230))
            MS.panel(p, 40, H - 170, 900, 130)
            MS.text(p, 64, H - 160, f"{person} — real swing", 44, True)
            MS.text(p, 66, H - 98, f"iPhone video · 30 fps · ½ speed · tag {'tracked' if tracked else 'lost (blur / facing away)'}",
                    24, color=(200, 210, 220))
            MS.panel(p, W - 470, H - 110, 430, 70, 130)
            from PySide6.QtGui import QColor, QPen
            from PySide6.QtCore import QRectF
            p.setPen(QPen(QColor(70, 235, 70), 4))
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(W - 450, H - 94, 18, 18))
            MS.text(p, W - 422, H - 101, "AprilTag used for pose", 22)
            p.setPen(QPen(QColor(240, 60, 50), 5))
            p.drawLine(W - 452, H - 58, W - 430, H - 58)
            MS.text(p, W - 422, H - 72, "paddle path", 22)
        img = MS.qt_paint(img, fn)
        out += [img] * SLOW
    n = len(out)
    clean = cv2.resize(src[(i0 + i1) // 2], (W, H), interpolation=cv2.INTER_CUBIC)
    return [MS.fade(f, min(k / (0.25 * FPS), (n - k) / (0.25 * FPS), 1.0)) for k, f in enumerate(out)], clean


def results_frames(r, person):
    page = AnalysisPage()
    page.resize(W, H)
    page.set_result(r)
    page.show()
    for _ in range(5):
        _app.processEvents()
    q = page.grab().toImage().convertToFormat(page.grab().toImage().Format.Format_RGB888)
    shot = np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.bytesPerLine())[:, :q.width() * 3]
    shot = cv2.cvtColor(shot.reshape(q.height(), q.width(), 3), cv2.COLOR_RGB2BGR)
    page.close()
    shot = cv2.resize(shot, (W, H), interpolation=cv2.INTER_AREA)
    n = int(RESULTS_S * FPS)
    out = []
    for k in range(n):
        z = 1.0 + 0.05 * k / n                      # slow push-in
        M = cv2.getRotationMatrix2D((W * 0.3, H * 0.35), 0, z)
        img = cv2.warpAffine(shot, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        def fn(p):
            MS.panel(p, W - 560, H - 120, 520, 80, 210)
            MS.text(p, W - 540, H - 108, f"{person} — SwingTrack results", 30, True)
        img = MS.qt_paint(img, fn)
        out.append(MS.fade(img, min(k / (0.3 * FPS), (n - k) / (0.3 * FPS), 1.0)))
    return out, shot


def card(bg, title, lines, dur):
    base = cv2.convertScaleAbs(cv2.GaussianBlur(bg, (0, 0), 9), alpha=0.4)
    n = int(dur * FPS)
    out = []
    for k in range(n):
        def fn(p):
            MS.text(p, 0, H / 2 - 150, title, 110, True, align=Qt.AlignHCenter | Qt.AlignTop, w=W)
            for j, (s, px, col) in enumerate(lines):
                MS.text(p, 0, H / 2 + 5 + j * 60, s, px, color=col, align=Qt.AlignHCenter | Qt.AlignTop, w=W)
        out.append(MS.fade(MS.qt_paint(base.copy(), fn), min(k / (0.4 * FPS), (n - k) / (0.4 * FPS), 1.0)))
    return out


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "media" / "SwingTrack_real_swings.mp4"
    segs, shots, first = [], [], None
    for clip, person, win in SWINGS:
        print("analysing", clip, flush=True)
        r = analyse(clip)
        tf, clean = tracking_frames(r, person, win)
        rf, shot = results_frames(r, person)
        first = first if first is not None else clean
        segs += tf + rf
        shots.append(shot)
    title = card(first, "SwingTrack", [("Real pickleball swings — AprilTag tracking + analysis", 40, (220, 230, 240)),
                                       (f"{len(SWINGS)} players  ·  iPhone video  ·  one 150 mm tag on the paddle", 30,
                                        (170, 200, 230))], TITLE_S)
    end = card(shots[-1], "SwingTrack", [("Calibrated phone camera  →  tag pose every frame  →  speed, path & plane", 34,
                                          (220, 230, 240)),
                                         ("Filmed at 30 fps: speeds are estimates — 240 fps slo-mo next", 28,
                                          (170, 200, 230))], END_S)
    frames = title + segs + end
    import imageio_ffmpeg
    w = imageio_ffmpeg.write_frames(str(out), (W, H), fps=FPS, codec="libx264", pix_fmt_in="bgr24",
                                    output_params=["-crf", "18", "-preset", "slow", "-movflags", "+faststart"],
                                    macro_block_size=8)
    w.send(None)
    for f in frames:
        w.send(np.ascontiguousarray(f).tobytes())
    w.close()
    print(f"wrote {out} ({len(frames) / FPS:.1f} s)")
    idx = np.linspace(10, len(frames) - 10, 8).astype(int)
    sheet = np.vstack([np.hstack([cv2.resize(frames[i], (640, 360)) for i in idx[r * 4:(r + 1) * 4]]) for r in range(2)])
    cv2.imwrite(str(out.with_suffix(".preview.jpg")), sheet)


if __name__ == "__main__":
    main()
