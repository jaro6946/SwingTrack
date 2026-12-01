"""Monte Carlo: many randomised swings, each seen by every selected camera.
Produces error statistics per camera and a camera ranking."""
from __future__ import annotations

import copy
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field

import numpy as np

from .simulation import SimSettings, param_errors, run_sim

METRICS = {
    "swing": [  # key, label, unit, tolerance used for scoring (what counts as "1 unit of bad")
        ("peak_speed", "Peak speed", "m/s", 0.5),
        ("plane", "Swing plane", "deg", 1.0),
        ("path", "Swing path", "deg", 1.0),
        ("attack", "Attack angle", "deg", 1.0),
        ("downswing_ms", "Downswing time", "ms", 10.0),
    ],
    "toetouch": [
        ("min_height", "Lowest fingertip height", "cm", 1.0),
        ("reach", "Reach past toes", "cm", 1.0),
        ("desc_s", "Descent time", "s", 0.05),
        ("v_down", "Peak speed down", "m/s", 0.05),
    ],
}
SCORED = {"swing": ["peak_speed", "plane", "path", "attack"],
          "toetouch": ["min_height", "reach", "desc_s", "v_down"]}


def _trial(args):
    s, trial, cam_idx, cam_name = args
    seed = int(s.seed) * 100003 + trial
    try:
        r = run_sim(s, trial_seed=seed, camera_name=cam_name, keep_frames=False, cam_index=cam_idx)
    except Exception as e:                                    # keep the run going
        return dict(trial=trial, camera=cam_name, ok=False, error=repr(e), det=0.0, pos_rms=float("nan"),
                    meas={}, truth={}, motion={})
    pe = param_errors(r.meas, r.truth)
    return dict(trial=trial, camera=cam_name, ok=bool(r.meas.ok), error="",
                det=r.detection_rate, pos_rms=r.pos_rms_cm,
                meas={k: v[0] for k, v in pe.items()}, truth={k: v[1] for k, v in pe.items()},
                err={k: v[2] for k, v in pe.items()},
                motion=dict(speed_scale=r.motion.speed_scale, plane=r.motion.plane_offset_deg,
                            path=r.motion.path_deg, height=r.motion.height),
                ref=r.track.frame_ref, kind=r.kind)


@dataclass
class MonteCarloResult:
    settings: SimSettings
    cameras: list
    n_trials: int
    kind: str
    rows: list = field(default_factory=list)

    def rows_for(self, cam):
        return [r for r in self.rows if r["camera"] == cam]

    def errors(self, cam, key):
        return np.array([r["err"][key] for r in self.rows_for(cam)
                         if r.get("err") and r["err"].get(key) is not None], float)

    def camera_stats(self):
        out = {}
        for cam in self.cameras:
            rows = self.rows_for(cam)
            n = len(rows)
            st = dict(n=n, det=float(np.mean([r["det"] for r in rows])) if rows else 0.0,
                      pos_rms=float(np.nanmedian([r["pos_rms"] for r in rows])) if rows else float("nan"),
                      metrics={})
            fails = 0
            for key, label, unit, tol in METRICS[self.kind]:
                e = self.errors(cam, key)
                if len(e) == 0:
                    st["metrics"][key] = dict(n=0, bias=np.nan, sd=np.nan, rmse=np.nan, p95=np.nan)
                    continue
                st["metrics"][key] = dict(n=len(e), bias=float(np.mean(e)), sd=float(np.std(e)),
                                          rmse=float(np.sqrt(np.mean(e ** 2))),
                                          p95=float(np.percentile(np.abs(e), 95)))
            ok = [r for r in rows if r["ok"] and all(r["err"].get(k) is not None for k in SCORED[self.kind])]
            fails = n - len(ok)
            st["fail_frac"] = fails / n if n else 1.0
            terms = []
            for key, label, unit, tol in METRICS[self.kind]:
                if key in SCORED[self.kind]:
                    m = st["metrics"][key]
                    terms.append((m["rmse"] / tol) ** 2 if np.isfinite(m["rmse"]) else 100.0)
            st["score"] = math.sqrt(np.mean(terms)) + 10 * st["fail_frac"] if terms else float("inf")
            out[cam] = st
        return out

    def ranking(self):
        st = self.camera_stats()
        return sorted(st.items(), key=lambda kv: kv[1]["score"])

    def truth_stats(self):
        """Distribution of the *true* swing parameters (the injected variation)."""
        if not self.cameras:
            return {}
        rows = self.rows_for(self.cameras[0])
        out = {}
        for key, label, unit, tol in METRICS[self.kind]:
            v = np.array([r["truth"].get(key) for r in rows if r["truth"].get(key) is not None], float)
            if len(v):
                out[key] = dict(label=label, unit=unit, mean=float(v.mean()), sd=float(v.std()),
                                min=float(v.min()), max=float(v.max()))
        return out


def run_monte_carlo(s: SimSettings, n_trials: int, cameras: list, workers: int | None = None,
                    progress=None, cancelled=None, window_only=True) -> MonteCarloResult:
    s = copy.deepcopy(s)
    s.window_only = window_only
    from .activities import ACTIVITIES
    kind = "swing" if ACTIVITIES[s.activity].is_swing else "toetouch"
    res = MonteCarloResult(s, list(cameras), n_trials, kind)
    jobs = [(s, t, ci, c) for t in range(n_trials) for ci, c in enumerate(cameras)]
    total = len(jobs)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    done = 0
    if workers <= 1:
        for j in jobs:
            if cancelled and cancelled():
                break
            res.rows.append(_trial(j))
            done += 1
            if progress:
                progress(done, total)
        return res
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_trial, j) for j in jobs]
        for f in as_completed(futs):
            if cancelled and cancelled():
                for g in futs:
                    g.cancel()
                break
            try:
                res.rows.append(f.result())
            except Exception as e:     # pragma: no cover
                pass
            done += 1
            if progress:
                progress(done, total)
    res.rows.sort(key=lambda r: (r["trial"], r["camera"]))
    return res
