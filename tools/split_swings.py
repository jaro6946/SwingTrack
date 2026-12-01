"""Split recorded videos into one clip per swing.

    python tools/split_swings.py OUT_DIR VIDEO [VIDEO ...] [--profile NAME] [--family tag25h9]
                                 [--id 0] [--size-mm 150] [--min-speed 3.0]

Tracks the equipment tag in every frame (pose from the calibrated camera), finds
moments where the tag moves fast (a swing), merges nearby events and writes a clip
of each swing with ~1 s of lead-in and follow-through. During the fastest part of a
30 fps swing the tag is often too blurred to detect, so the speed over a detection
gap (distance / gap time) is also used: it is a lower bound on the real speed.

Writes OUT_DIR/<video>_swingNN.mp4, a contact sheet per swing and swings.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from swingtrack.calibration import fov_intrinsics, list_profiles  # noqa: E402
from swingtrack.detection import IPPE_ORDER, TagDetector  # noqa: E402
from swingtrack.tags import global_tag_id, tag_local_corners  # noqa: E402


def track_tag(path, K, dist, gid, family, size):
    """Per frame: tag centre in camera coords (nan if not seen), sharpness, brightness."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    det = TagDetector(decimate=1.0, families=(family,), min_margin=20)
    obj = tag_local_corners(size)[IPPE_ORDER].astype(np.float32)
    P, sharp, bright = [], [], []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        sharp.append(float(cv2.Laplacian(small, cv2.CV_32F).var()))
        bright.append(float(small.mean()))
        p = np.full(3, np.nan)
        for d in det.detect(g):
            if d.tag_id == gid:
                img = d.corners[IPPE_ORDER].astype(np.float32)
                ok2, rv, tv = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok2:
                    p = tv.ravel()
        P.append(p)
    cap.release()
    return fps, np.array(P), np.array(sharp), np.array(bright)


def find_swings(t, P, min_speed, merge_s=1.0, max_gap=0.5):
    """Events = consecutive detections (<= max_gap apart) moving faster than min_speed."""
    seen = np.where(np.isfinite(P[:, 0]))[0]
    ev = []
    for a, b in zip(seen[:-1], seen[1:]):
        dt = t[b] - t[a]
        if 0 < dt <= max_gap:
            v = np.linalg.norm(P[b] - P[a]) / dt
            if v >= min_speed:
                ev.append((t[a], t[b], v))
    swings = []
    for a, b, v in ev:
        if swings and a - swings[-1][1] <= merge_s:
            s = swings[-1]
            swings[-1] = (s[0], max(s[1], b), max(s[2], v), s[3] + 1)
        else:
            swings.append((a, b, v, 1))
    return swings


def write_clip(src, out, f0, f1, fps):
    import imageio_ffmpeg
    cap = cv2.VideoCapture(str(src))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    ok, im = cap.read()
    H, W = im.shape[:2]
    w = imageio_ffmpeg.write_frames(str(out), (W, H), fps=fps, codec="libx264", pix_fmt_in="bgr24",
                                    output_params=["-crf", "14", "-preset", "slow"], macro_block_size=8)
    w.send(None)
    frames = []
    for _ in range(f0, f1):
        if not ok:
            break
        w.send(np.ascontiguousarray(im).tobytes())
        frames.append(im)
        ok, im = cap.read()
    w.close()
    cap.release()
    return frames


def contact_sheet(frames, out, fps, f0, n=8):
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    tiles = []
    for i in idx:
        im = cv2.resize(frames[i], (480, 270), interpolation=cv2.INTER_AREA)
        cv2.putText(im, f"{(f0 + i) / fps:.2f}s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(im)
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--profile", default="")
    ap.add_argument("--hfov", type=float, default=65.0)
    ap.add_argument("--family", default="tag25h9")
    ap.add_argument("--id", type=int, default=0)
    ap.add_argument("--size-mm", type=float, default=150.0)
    ap.add_argument("--min-speed", type=float, default=4.0)
    ap.add_argument("--merge", type=float, default=1.6, help="events closer than this (s) are one swing")
    ap.add_argument("--max-covered", type=float, default=0.35, help="skip clips with more covered/blurred frames than this")
    ap.add_argument("--pre", type=float, default=1.0)
    ap.add_argument("--post", type=float, default=1.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gid = global_tag_id(a.family, a.id)
    rows = []
    for v in a.videos:
        v = Path(v)
        cap = cv2.VideoCapture(str(v))
        W, H = int(cap.get(3)), int(cap.get(4))
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        prof = next((p for p in list_profiles() if a.profile and a.profile in p.name), None)
        if prof is not None:
            K, dist = prof.scaled_to(W, H), np.asarray(prof.dist, float)
        else:
            K, dist = fov_intrinsics(W, H, a.hfov), np.zeros(5)
        fps, P, sharp, bright = track_tag(v, K, dist, gid, a.family, a.size_mm / 1000)
        t = np.arange(len(P)) / fps
        sw = find_swings(t, P, a.min_speed, merge_s=a.merge)
        # lens covered / out of focus: much blurrier than this video's typical frame, or washed out
        covered = (sharp < 0.25 * np.median(sharp)) | (bright > 225) | (bright < 25)
        print(f"{v.name}: {np.isfinite(P[:, 0]).mean() * 100:.0f}% frames with tag, {len(sw)} swing(s)", flush=True)
        # clip windows, split at midpoints so neighbouring swings don't overlap
        wins = []
        for k, (t0, t1, vmax, nev) in enumerate(sw):
            s0 = max(0.0, t0 - a.pre)
            s1 = min(len(P) / fps, t1 + a.post)
            if k > 0:
                s0 = max(s0, (sw[k - 1][1] + t0) / 2)
            if k + 1 < len(sw):
                s1 = min(s1, (t1 + sw[k + 1][0]) / 2)
            wins.append((s0, s1, t0, t1, vmax, nev))
        for k, (s0, s1, t0, t1, vmax, nev) in enumerate(wins, 1):
            f0, f1 = int(s0 * fps), min(int(np.ceil(s1 * fps)), n_total)
            cov = float(covered[f0:f1].mean())
            # also require the fast part itself to be visible
            fc = covered[int(t0 * fps):int(t1 * fps) + 1]
            if cov > a.max_covered or (len(fc) and fc.mean() > 0.5):
                print(f"   skipped {s0:6.2f}-{s1:6.2f} s: lens covered/blurred in {cov * 100:.0f}% of frames", flush=True)
                continue
            k = sum(1 for r in rows if r["source"] == v.name) + 1
            name = f"{v.stem}_swing{k:02d}"
            frames = write_clip(v, out / f"{name}.mp4", f0, f1, fps)
            contact_sheet(frames, out / f"{name}_sheet.jpg", fps, f0)
            seen = np.isfinite(P[f0:f1, 0])
            rows.append(dict(clip=f"{name}.mp4", source=v.name, start_s=round(s0, 2), end_s=round(s1, 2),
                             fast_from_s=round(t0, 2), fast_to_s=round(t1, 2),
                             min_peak_speed_mps=round(float(vmax), 1), covered_pct=round(cov * 100), tag_seen_pct=round(float(seen.mean() * 100)),
                             median_sharpness=round(float(np.median(sharp[f0:f1])), 1),
                             mean_distance_m=round(float(np.nanmedian(P[f0:f1, 2])), 2) if seen.any() else ""))
            print(f"   {name}: {s0:6.2f}-{s1:6.2f} s, fast {t0:.2f}-{t1:.2f}, >= {vmax:.1f} m/s, "
                  f"tag seen {seen.mean() * 100:.0f}%", flush=True)
    if rows:
        with open(out / "swings.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
