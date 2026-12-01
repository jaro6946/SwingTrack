"""Run one simulated capture: sample randomness -> render frames from a virtual
camera -> detect tags -> estimate pose -> analyse, and compare with truth."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

from .activities import MotionParams, make_activity, make_camera
from .analysis import analyze, analyze_truth
from .detection import FrameProcessor, TagDetector
from .geometry import make_T
from .renderer import EnvParams, Renderer
from .tags import floor_mount


@dataclass
class RandomSettings:
    enabled: bool = False
    # swing motion
    motion: bool = True
    speed_pct: float = 6.0          # 1-sigma variation of swing speed
    plane_deg: float = 2.0
    path_deg: float = 2.5
    impact_deg: float = 2.0
    tempo_pct: float = 10.0
    height_cm: float = 6.0
    reach_deg: float = 6.0          # toe touch flexibility
    # camera / sensor
    sensor: bool = True
    noise_sigma: float = 3.0        # extra pixel noise (gray levels, 1-sigma upper bound)
    cam_pos_cm: float = 2.0         # camera position error (1-sigma per axis)
    cam_rot_deg: float = 0.5        # camera orientation error
    focal_pct: float = 1.0          # focal length (calibration) error
    # environment
    env: bool = True
    brightness_pct: float = 25.0
    gradient_pct: float = 20.0
    occlusion_pct: float = 5.0      # chance per tag per frame of partial occlusion


@dataclass
class SimSettings:
    activity: str = "golf"
    athlete_height: float = 1.78
    camera: str = "Front (face-on)"
    orbit: tuple = (30.0, 10.0, 4.5)
    width: int = 1920
    height: int = 1080
    hfov: float = 60.0
    fps: float = 240.0
    shutter: float = 4000.0         # 1/s  (exposure = 1/shutter)
    rolling_shutter_ms: float = 0.0
    motion_blur: bool = True
    base_noise: float = 1.5
    enabled_tags: dict = field(default_factory=dict)   # tag_id -> bool (missing = default)
    tag_sizes: dict = field(default_factory=dict)      # tag_id -> size (m)
    floor_tag: bool = True
    floor_size: float = 0.15
    smooth_ms: float = 30.0
    window_only: bool = False
    random: RandomSettings = field(default_factory=RandomSettings)
    seed: int = 1


@dataclass
class SimResult:
    settings: SimSettings
    camera_name: str
    activity: object
    cam_nominal: object
    cam_true: object
    track: object
    meas: object
    truth: object
    truth_times: np.ndarray
    truth_pts: np.ndarray
    truth_at_frames: np.ndarray
    pos_rms_cm: float
    frames: list | None
    motion: MotionParams
    env: EnvParams
    kind: str

    @property
    def detection_rate(self):
        return self.track.detection_rate


# --------------------------------------------------------------------------- sampling
def sample_motion(s: SimSettings, rng) -> MotionParams:
    r = s.random
    mp = MotionParams(height=s.athlete_height)
    if r.enabled and r.motion:
        mp.speed_scale = float(np.clip(1 + rng.normal(0, r.speed_pct / 100), 0.6, 1.4))
        mp.plane_offset_deg = float(rng.normal(0, r.plane_deg))
        mp.path_deg = float(rng.normal(0, r.path_deg))
        mp.impact_offset_deg = float(rng.normal(0, r.impact_deg))
        mp.tempo_scale = float(np.clip(1 + rng.normal(0, r.tempo_pct / 100), 0.6, 1.5))
        mp.height = float(s.athlete_height + rng.normal(0, r.height_cm / 100))
        mp.reach_offset_deg = float(np.clip(rng.normal(0, r.reach_deg), -25, 15))
    return mp


def sample_env(s: SimSettings, rng) -> EnvParams:
    r = s.random
    env = EnvParams(noise_sigma=s.base_noise, exposure=1.0 / s.shutter if s.shutter > 0 else 0.0,
                    rolling_shutter=s.rolling_shutter_ms / 1000.0, blur=s.motion_blur)
    if r.enabled and r.sensor:
        env.noise_sigma = s.base_noise + abs(rng.uniform(0, r.noise_sigma))
    if r.enabled and r.env:
        env.brightness = float(np.clip(1 + rng.normal(0, r.brightness_pct / 100), 0.35, 1.6))
        env.gradient = float(rng.uniform(-1, 1) * r.gradient_pct / 100)
        env.occlusion_prob = r.occlusion_pct / 100
    return env


def enabled_mounts(act, s: SimSettings):
    out = []
    for m in act.body_def.mounts:
        on = s.enabled_tags.get(m.tag_id, m.default_on)
        if on:
            m2 = copy.copy(m)
            if m.tag_id in s.tag_sizes:
                m2.size = float(s.tag_sizes[m.tag_id])
            out.append(m2)
    return out


def build_scene(s: SimSettings, mp: MotionParams | None = None, camera_name=None):
    act = make_activity(s.activity, mp or MotionParams(height=s.athlete_height))
    cam = make_camera(act, camera_name or s.camera, s.width, s.height, s.hfov, s.orbit)
    mounts = enabled_mounts(act, s)
    fm = floor_mount(s.floor_size) if s.floor_tag else None
    return act, cam, mounts, fm


def preview_frame(s: SimSettings, t, renderer_cache: dict | None = None):
    """Clean render for the GUI preview (cached renderer per configuration)."""
    key = (s.activity, s.athlete_height, s.camera, tuple(s.orbit), s.width, s.height, s.hfov,
           tuple(sorted(s.enabled_tags.items())), tuple(sorted(s.tag_sizes.items())), s.floor_tag, s.floor_size)
    r = renderer_cache.get(key) if renderer_cache is not None else None
    if r is None:
        act, cam, mounts, fm = build_scene(s)
        r = Renderer(act, cam, mounts, fm)
        if renderer_cache is not None:
            renderer_cache.clear()
            renderer_cache[key] = r
    return r.render_clean(min(t, r.act.duration)), r.act


# --------------------------------------------------------------------------- run
def run_sim(s: SimSettings, trial_seed: int | None = None, camera_name: str | None = None,
            keep_frames: bool = True, progress=None, cancelled=None, cam_index: int = 0) -> SimResult:
    seed = s.seed if trial_seed is None else trial_seed
    rng_motion = np.random.default_rng([seed, 0])
    rng_sensor = np.random.default_rng([seed, 1, cam_index])
    mp = sample_motion(s, rng_motion)
    if s.random.enabled:
        mp.start_delay = float(rng_motion.uniform(0, 0.05))
    env = sample_env(s, rng_sensor)
    camera_name = camera_name or s.camera
    act, cam_nom, mounts, fm = build_scene(s, mp, camera_name)
    r = s.random
    if r.enabled and r.sensor:
        cam_true = cam_nom.perturbed(rng_sensor, r.cam_pos_cm / 100, r.cam_rot_deg, r.focal_pct / 100)
    else:
        cam_true = cam_nom
    rend = Renderer(act, cam_true, mounts, fm)

    t0, t1 = act.window() if s.window_only else (0.0, act.duration)
    phase = float(rng_sensor.uniform(0, 1 / s.fps)) if r.enabled else 0.0
    times = np.arange(t0 + phase, t1, 1.0 / s.fps)
    proc = FrameProcessor(mounts, cam_nom.K, None, fm)
    frames = [] if keep_frames else None
    rng_frames = np.random.default_rng([seed, 2, cam_index])
    for k, t in enumerate(times):
        if cancelled is not None and cancelled():
            break
        img = rend.render(t, env, rng_frames)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        proc.process(gray, t)
        if keep_frames:
            frames.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1])
        if progress is not None and k % 4 == 0:
            progress(k + 1, len(times))
    times = times[: len(proc.records)]

    R_f, p_f = act.floor_T()
    T_world_floor = make_T(R_f, p_f)
    track = proc.finalize(act.body_def.tracked_point, cam_nom.T_world_cam, "camera (surveyed)", T_world_floor)

    kind = "swing" if act.is_swing else "toetouch"
    kw = {} if act.is_swing else dict(toe_y=act.toe_y, floor_z=0.0)
    meas = analyze(kind, track.times, track.points, s.smooth_ms, **kw)
    tt = np.arange(t0, t1, 1 / (2000.0 if act.is_swing else 250.0))
    tp = act.tracked_point(tt)
    truth = analyze_truth(kind, tt, tp, **kw)
    truth_frames = act.tracked_point(times) if len(times) else np.zeros((0, 3))
    ok = np.isfinite(meas.pos[:, 0]) if len(times) else np.zeros(0, bool)
    pos_rms = float(np.sqrt(np.mean(np.sum((meas.pos[ok] - truth_frames[ok]) ** 2, 1)))) * 100 if ok.any() else float("nan")
    return SimResult(s, camera_name, act, cam_nom, cam_true, track, meas, truth, tt, tp, truth_frames,
                     pos_rms, frames, mp, env, kind)


def param_errors(meas, truth):
    """dict key -> (measured, truth, error)."""
    out = {}
    for p in meas.params:
        tv = truth.get(p.key)
        mv = p.value
        err = None
        if mv is not None and tv is not None and np.isfinite(mv) and np.isfinite(tv):
            err = mv - tv
            if p.key == "path" or p.key == "attack":
                err = (err + 180) % 360 - 180
        out[p.key] = (mv, tv, err)
    return out
