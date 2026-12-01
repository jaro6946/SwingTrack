"""Trajectory clean-up, smoothing and swing / stretch parameter extraction.

Conventions (analysis frame): +z up, +x = target direction, athlete stands on
the +y side of the ball (faces -y).
  * Swing path  : horizontal direction of head travel at impact relative to the
                  target line, + = in-to-out, - = out-to-in.
  * Attack angle: vertical direction of head travel at impact, + = upward.
  * Swing plane : inclination from horizontal of the best-fit plane through the
                  downswing head path (top of backswing -> impact).
  * Impact      : instant of peak head speed (no ball in the analysis).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks, savgol_filter

MPS_TO_MPH = 2.23694


@dataclass
class Param:
    key: str
    label: str
    value: float | None
    unit: str = ""
    fmt: str = "{:.1f}"

    def text(self):
        return "—" if self.value is None or not np.isfinite(self.value) else self.fmt.format(self.value)


@dataclass
class Analysis:
    kind: str                         # "swing" / "toetouch"
    params: list[Param]
    times: np.ndarray
    pos: np.ndarray                   # smoothed positions (NaN gaps)
    vel: np.ndarray
    speed: np.ndarray
    raw_pos: np.ndarray | None = None
    events: dict = field(default_factory=dict)   # name -> time
    plane: tuple | None = None        # (centroid, normal) of fitted plane
    ok: bool = True
    message: str = ""

    def get(self, key):
        for p in self.params:
            if p.key == key:
                return p.value
        return None


# --------------------------------------------------------------------------- cleaning
def _loo_residuals(T, P, half=6):
    """Leave-one-out residual of each point vs a local quadratic (in time)
    fitted to its valid neighbours within +/- `half` samples."""
    n = len(T)
    res = np.full(n, np.nan)
    for k in range(n):
        a, b = max(0, k - half), min(n, k + half + 1)
        nb = [j for j in range(a, b) if j != k]
        if len(nb) < 4:
            continue
        tt = T[nb] - T[k]
        A = np.stack([np.ones_like(tt), tt, tt * tt], 1)
        coef, *_ = np.linalg.lstsq(A, P[nb], rcond=None)
        # robust re-fit: drop the neighbour that fits worst (it may be a spike)
        r = np.linalg.norm(A @ coef - P[nb], axis=1)
        if len(nb) > 5:
            keep = r < r.max()
            coef, *_ = np.linalg.lstsq(A[keep], P[nb][keep], rcond=None)
        res[k] = np.linalg.norm(coef[0] - P[k])
    return res


def reject_outliers(times, pts, min_thr=0.02, k_sigma=5.0, max_iter=8):
    """Remove isolated bad fixes (pose flips, partly occluded tags).

    Each point is compared with a local quadratic fitted through its
    neighbours (leave-one-out).  Swings are locally smooth, bad poses stick out.
    Only the worst point in each neighbourhood is removed per pass, so one
    spike cannot get its neighbours rejected too."""
    pts = pts.copy()
    for _ in range(max_iter):
        idx = np.where(np.isfinite(pts[:, 0]))[0]
        if len(idx) < 7:
            break
        T, P = times[idx], pts[idx]
        fps = 1.0 / max(float(np.median(np.diff(T))), 1e-6)
        res = _loo_residuals(T, P, half=max(3, int(round(0.025 * fps))))
        ok = np.isfinite(res)
        if not ok.any():
            break
        sig = 1.4826 * np.median(res[ok]) + 1e-9
        thr = max(min_thr, k_sigma * sig)
        bad = []
        for k in np.where(ok & (res > thr))[0]:
            a, b = max(0, k - 3), min(len(idx), k + 4)
            if res[k] >= np.nanmax(res[a:b]):
                bad.append(idx[k])
        if not bad:
            break
        pts[bad] = np.nan
    return pts


def smooth_track(times, pts, smooth_ms=30.0, max_gap_ms=40.0):
    """Bridge short gaps (<= max_gap_ms) with a local cubic fit and apply a
    Savitzky-Golay filter per continuous segment.
    Returns (pos, vel) with NaN where the track is missing."""
    n = len(times)
    pos = np.full((n, 3), np.nan)
    vel = np.full((n, 3), np.nan)
    if n < 3:
        return pos, vel
    dt = float(np.median(np.diff(times)))
    fps = 1.0 / dt
    valid = np.isfinite(pts[:, 0])
    filled = pts.copy()
    # fill short gaps
    idx = np.where(valid)[0]
    if len(idx) < 4:
        return pos, vel
    low_fps = fps < 100
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > 1 and times[b] - times[a] <= max_gap_ms / 1000 + 1e-9 and low_fps:
            # low frame rate: the fastest (blurred) part of the swing is often missing.
            # Interpolating cubic spline through the 3 detections either side of the gap.
            k = np.searchsorted(idx, a)
            nb = np.concatenate([idx[max(0, k - 2):k + 1], idx[k + 1:k + 4]])
            if len(nb) >= 4:
                cs = CubicSpline(times[nb], pts[nb], axis=0)
                filled[a + 1:b] = cs(times[a + 1:b])
            else:
                for j in range(a + 1, b):
                    s = (j - a) / (b - a)
                    filled[j] = pts[a] * (1 - s) + pts[b] * s
        elif b - a > 1 and times[b] - times[a] <= max_gap_ms / 1000 + 1e-9:
            # cubic least-squares through up to 4 valid samples on each side
            k = np.searchsorted(idx, a)
            nb = np.concatenate([idx[max(0, k - 3):k + 1], idx[k + 1:k + 5]])
            if len(nb) >= 5:
                tc = times[nb] - times[a]
                deg = 3 if len(nb) >= 6 else 2
                C = np.polyfit(tc, pts[nb], deg)
                for j in range(a + 1, b):
                    filled[j] = np.polyval(C, times[j] - times[a]) if C.ndim == 1 else                         np.array([np.polyval(C[:, c], times[j] - times[a]) for c in range(3)])
            else:
                for j in range(a + 1, b):
                    s = (j - a) / (b - a)
                    filled[j] = pts[a] * (1 - s) + pts[b] * s
    ok = np.isfinite(filled[:, 0])
    win = int(round(smooth_ms / 1000 * fps))
    win = max(3 if low_fps else 5, win | 1)
    # segments
    i = 0
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < n and ok[j]:
            j += 1
        seg = filled[i:j]
        L = j - i
        if L >= 3:
            w = min(win, L if L % 2 else L - 1)
            po = max(1, min(3, w - 2))          # cubic: keeps the sharp speed peak at impact
            pos[i:j] = savgol_filter(seg, w, po, axis=0)
            vel[i:j] = savgol_filter(seg, w, po, deriv=1, delta=dt, axis=0)
        i = j
    return pos, vel


def _interp_pos(times, pos, t):
    i = np.searchsorted(times, t)
    if i <= 0 or i >= len(times):
        return None
    a, b = pos[i - 1], pos[i]
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return None
    f = (t - times[i - 1]) / (times[i] - times[i - 1])
    return a + (b - a) * f


def _chord_velocity(times, pos, t, half):
    """Average velocity over [t-half, t+half] (central chord of the path)."""
    a = _interp_pos(times, pos, t - half)
    b = _interp_pos(times, pos, t + half)
    if a is None or b is None:
        return None
    return (b - a) / (2 * half)


def _interp_peak(s, i):
    """Parabolic refinement of a sampled maximum -> (value, fractional offset)."""
    if 0 < i < len(s) - 1 and np.all(np.isfinite(s[i - 1:i + 2])):
        a, b, c = s[i - 1], s[i], s[i + 1]
        den = a - 2 * b + c
        if den < 0:
            d = 0.5 * (a - c) / den
            d = float(np.clip(d, -0.5, 0.5))
            return b - 0.25 * (a - c) * d, d
    return float(s[i]), 0.0


# --------------------------------------------------------------------------- swing
def analyze_swing(times, pos, vel, raw=None) -> Analysis:
    speed = np.linalg.norm(vel, axis=1)
    A = Analysis("swing", [], times, pos, vel, speed, raw)
    if np.sum(np.isfinite(speed)) < 6:
        A.ok = False
        A.message = "Not enough tracked frames to analyse the swing."
        A.params = _swing_params_empty()
        return A
    i_pk = int(np.nanargmax(speed))
    dt = float(np.median(np.diff(times)))
    # impact = vertex of a least-squares parabola through the speed samples
    # within +/-30 ms of the maximum (much less jitter than the single max sample)
    win = (times >= times[i_pk] - 0.030) & (times <= times[i_pk] + 0.030) & np.isfinite(speed)
    t_imp, peak = times[i_pk], float(speed[i_pk])
    if win.sum() >= 4:
        tc = times[win] - times[i_pk]
        c2, c1, c0 = np.polyfit(tc, speed[win], 2)
        if c2 < 0:
            tv = float(np.clip(-c1 / (2 * c2), tc.min(), tc.max()))
            t_imp = times[i_pk] + tv
            peak = float(c0 + c1 * tv + c2 * tv * tv)
    peak = max(peak, float(speed[i_pk])) if win.sum() < 4 else peak
    v_imp = np.array([np.interp(t_imp, times[np.isfinite(vel[:, k])], vel[np.isfinite(vel[:, k]), k]) for k in range(3)])

    # top of backswing: local speed minimum below 30% of peak, walking back
    finite = np.where(np.isfinite(speed))[0]

    def prev_valid(i, max_skip=12):
        k = np.searchsorted(finite, i) - 1
        if k >= 0 and i - finite[k] <= max_skip:
            return int(finite[k])
        return None

    # Phase search uses a heavily smoothed speed (80 ms) so single noisy samples
    # cannot stop the search early.
    _, v_heavy = smooth_track(times, pos, 80.0)
    sh = np.linalg.norm(v_heavy, axis=1)
    sh = np.where(np.isfinite(sh), sh, speed)
    # walk back through the downswing until speed falls below 30 % of peak
    i = i_pk
    while True:
        j = prev_valid(i)
        if j is None:
            break
        i = j
        if np.isfinite(sh[j]) and sh[j] < 0.3 * peak:
            break
    # then the slow region before it (top of backswing / batting load):
    # the top is the LATEST sample close to the minimum speed in that region
    lo = i
    k = i
    while True:
        j = prev_valid(k)
        if j is None or times[j] < times[i] - 0.8 or (np.isfinite(sh[j]) and sh[j] > 0.3 * peak):
            break
        k = lo = j
    reg = np.arange(lo, i + 1)
    reg = reg[np.isfinite(sh[reg])]
    i_top = i
    t_top = None
    if len(reg):
        smin = sh[reg].min()
        i_top = int(reg[sh[reg] <= smin + 0.04 * peak].max())
    if t_top is None:
        t_top = times[i_top]

    # backswing start (golf/pickleball): previous quiet period
    t_start = None
    j = i_top - 1
    while j > 0 and np.isfinite(speed[j]) and speed[j] < 0.08 * peak:
        j -= 1
    k = j
    while k > 0 and np.isfinite(speed[k]) and speed[k] >= 0.06 * peak:
        k -= 1
    if k > 0 and np.isfinite(speed[k]) and (times[i_top] - times[k]) > 0.15:
        t_start = times[k]

    ds = pos[i_top:i_pk + 1]
    ds = ds[np.isfinite(ds[:, 0])]
    plane_ang = plane_rms = None
    if len(ds) >= 4:
        c = ds.mean(0)
        _, sv, Vt = np.linalg.svd(ds - c)
        n = Vt[2]
        if n[2] < 0:
            n = -n
        plane_ang = math.degrees(math.acos(min(1.0, abs(n[2]))))
        plane_rms = float(np.sqrt(np.mean(((ds - c) @ n) ** 2)))
        A.plane = (c, n)
    arc = float(np.sum(np.linalg.norm(np.diff(ds, axis=0), axis=1))) if len(ds) > 1 else None

    v_dir = _chord_velocity(times, pos, t_imp, 0.010)
    if v_dir is None:
        v_dir = v_imp
    vx, vy, vz = v_dir
    path = math.degrees(math.atan2(-vy, vx))
    attack = math.degrees(math.atan2(vz, math.hypot(vx, vy)))
    p_imp = pos[i_pk]
    bs = (t_top - t_start) if t_start is not None else None
    dsw = t_imp - t_top
    A.events = {"top": t_top, "impact": t_imp}
    if t_start is not None:
        A.events["start"] = t_start
    A.params = [
        Param("peak_speed", "Peak head speed", peak, "m/s", "{:.2f}"),
        Param("peak_speed_mph", "Peak head speed", peak * MPS_TO_MPH, "mph", "{:.1f}"),
        Param("plane", "Swing plane angle (from horizontal)", plane_ang, "deg", "{:.1f}"),
        Param("path", "Swing path at impact (+ in-to-out)", path, "deg", "{:.1f}"),
        Param("attack", "Attack angle at impact (+ up)", attack, "deg", "{:.1f}"),
        Param("impact_height", "Head height at impact", float(p_imp[2]) * 100 if np.all(np.isfinite(p_imp)) else None, "cm", "{:.1f}"),
        Param("downswing_ms", "Downswing time (top -> impact)", dsw * 1000, "ms", "{:.0f}"),
        Param("backswing_ms", "Backswing time", bs * 1000 if bs else None, "ms", "{:.0f}"),
        Param("tempo", "Tempo ratio (back : down)", (bs / dsw) if bs and dsw > 0 else None, ": 1", "{:.2f}"),
        Param("arc", "Downswing arc length", arc, "m", "{:.2f}"),
        Param("plane_rms", "Plane fit RMS (path flatness)", plane_rms * 100 if plane_rms is not None else None, "cm", "{:.1f}"),
    ]
    return A


def _swing_params_empty():
    keys = [("peak_speed", "Peak head speed", "m/s"), ("peak_speed_mph", "Peak head speed", "mph"),
            ("plane", "Swing plane angle (from horizontal)", "deg"), ("path", "Swing path at impact (+ in-to-out)", "deg"),
            ("attack", "Attack angle at impact (+ up)", "deg"), ("impact_height", "Head height at impact", "cm"),
            ("downswing_ms", "Downswing time (top -> impact)", "ms"), ("backswing_ms", "Backswing time", "ms"),
            ("tempo", "Tempo ratio (back : down)", ": 1"), ("arc", "Downswing arc length", "m"),
            ("plane_rms", "Plane fit RMS (path flatness)", "cm")]
    return [Param(k, l, None, u) for k, l, u in keys]


# --------------------------------------------------------------------------- toe touch
def analyze_toetouch(times, pos, vel, toe_y=None, floor_z=0.0, raw=None) -> Analysis:
    speed = np.linalg.norm(vel, axis=1)
    A = Analysis("toetouch", [], times, pos, vel, speed, raw)
    z = pos[:, 2]
    ok = np.isfinite(z)
    if ok.sum() < 10:
        A.ok = False
        A.message = "Not enough tracked frames to analyse the stretch."
        A.params = [Param("min_height", "Lowest fingertip height above floor", None, "cm")]
        return A
    zf = z.copy()
    i_min = int(np.nanargmin(zf))
    first = np.where(ok)[0][: max(3, int(0.3 / np.median(np.diff(times))))]
    z0 = float(np.nanmedian(zf[first]))
    depth = z0 - zf[i_min]
    thr_top = z0 - 0.05 * depth
    thr_bot = zf[i_min] + 0.05 * depth

    def walk(i, step, cond):
        while 0 <= i + step < len(zf) and np.isfinite(zf[i + step]) and cond(zf[i + step]):
            i += step
        return i

    i_d0 = walk(i_min, -1, lambda v: v < thr_top)          # descent start
    i_d1 = walk(i_min, -1, lambda v: v < thr_bot)          # reach bottom
    i_h1 = walk(i_min, +1, lambda v: v < thr_bot)          # leave bottom
    i_a1 = walk(i_h1, +1, lambda v: v < thr_top)           # back up
    t = times
    desc = t[i_d1] - t[i_d0]
    hold = t[i_h1] - t[i_d1]
    asc = t[i_a1] - t[i_h1]

    def peak_speed(a, b):
        s = speed[a:b + 1]
        return float(np.nanmax(s)) if np.any(np.isfinite(s)) else None

    def units(a, b):
        s = speed[a:b + 1]
        s = s[np.isfinite(s)]
        if len(s) < 5:
            return None
        pk, _ = find_peaks(s, prominence=0.15 * s.max())
        return float(max(1, len(pk)))

    reach = None
    if toe_y is not None and np.all(np.isfinite(pos[i_min])):
        ys = pos[:, 1]
        reach = float(np.nanmax(toe_y - ys[i_d0:i_a1 + 1])) * 100
    A.events = {"descent start": t[i_d0], "bottom": t[i_min], "ascent end": t[i_a1]}
    A.params = [
        Param("min_height", "Lowest fingertip height above floor", (zf[i_min] - floor_z) * 100, "cm", "{:.1f}"),
        Param("reach", "Max reach past toe line (+ beyond toes)", reach, "cm", "{:.1f}"),
        Param("depth", "Fingertip travel (standing -> lowest)", depth * 100, "cm", "{:.1f}"),
        Param("desc_s", "Descent time", desc, "s", "{:.2f}"),
        Param("hold_s", "Hold time at bottom", hold, "s", "{:.2f}"),
        Param("asc_s", "Return time", asc, "s", "{:.2f}"),
        Param("v_down", "Peak fingertip speed - going down", peak_speed(i_d0, i_d1), "m/s", "{:.2f}"),
        Param("v_up", "Peak fingertip speed - coming up", peak_speed(i_h1, i_a1), "m/s", "{:.2f}"),
        Param("units_down", "Movement units going down (1 = smooth)", units(i_d0, i_d1), "", "{:.0f}"),
        Param("units_up", "Movement units coming up (1 = smooth)", units(i_h1, i_a1), "", "{:.0f}"),
    ]
    return A


def _reject_gross(times, pts, vmax=40.0):
    """Low frame rate: a real swing moves the tag ~0.3 m between frames, which the
    local-quadratic test would wrongly reject. Only drop physically impossible
    points (implied speed > vmax to both the previous and next detection)."""
    out = pts.copy()
    idx = np.where(np.isfinite(pts[:, 0]))[0]
    for k in range(1, len(idx) - 1):
        a, i, b = idx[k - 1], idx[k], idx[k + 1]
        va = np.linalg.norm(pts[i] - pts[a]) / (times[i] - times[a])
        vb = np.linalg.norm(pts[b] - pts[i]) / (times[b] - times[i])
        if va > vmax and vb > vmax:
            out[i] = np.nan
    return out


def analyze(kind, times, raw_pts, smooth_ms=30.0, max_gap_ms=40.0, **kw) -> Analysis:
    fps = 1.0 / float(np.median(np.diff(times))) if len(times) > 2 else 240.0
    clean = _reject_gross(times, raw_pts) if fps < 100 else reject_outliers(times, raw_pts)
    pos, vel = smooth_track(times, clean, smooth_ms, max_gap_ms)
    if kind == "swing":
        return analyze_swing(times, pos, vel, raw=raw_pts)
    return analyze_toetouch(times, pos, vel, raw=raw_pts, **kw)


def analyze_truth(kind, times, pts, **kw) -> Analysis:
    """Ground truth: dense, noise-free samples -> plain finite differences."""
    vel = np.gradient(pts, times, axis=0)
    if kind == "swing":
        return analyze_swing(times, pts, vel)
    return analyze_toetouch(times, pts, vel, **kw)
