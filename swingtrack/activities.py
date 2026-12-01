"""Simulated activities: motion models, equipment geometry, ideal tag layouts
and camera presets.

Swing model (golf / baseball / pickleball)
-----------------------------------------
The hands move on a circle (radius r_a) about a swing centre C that lies in a
tilted *swing plane*.  The plane contains the target-line direction e1 (rotated
by the path angle) and is inclined by beta from horizontal.  Inside the plane:
    arm angle  phi_a(t)   -> hand position      C + r_a (cos phi_a e2 + sin phi_a e1)
    club angle phi_c(t)   -> equipment direction (cos phi_c e2 + sin phi_c e1)
    lift tau(t)           -> tilts the equipment out of the plane (bat held up at load)
phi = 0 points from C straight "down the plane" (e2) to the low point.
The angles follow piecewise cubic Hermite curves so speed peaks at impact.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .body import Proportions, build_pose, body_primitives
from .geometry import Camera, frame_from_zx, normalize, rot_axis, rotz
from .tags import RigidBodyDef, TagMount, floor_mount, ring_of_tags

D2R = math.pi / 180


# --------------------------------------------------------------------------- helpers
def hermite(knots, t):
    """knots: list of (t, value, slope).  Constant outside the knot range."""
    ts = np.array([k[0] for k in knots], float)
    ys = np.array([k[1] for k in knots], float)
    ms = np.array([k[2] for k in knots], float)
    t = np.asarray(t, float)
    tc = np.clip(t, ts[0], ts[-1])
    i = np.clip(np.searchsorted(ts, tc, side="right") - 1, 0, len(ts) - 2)
    t0, t1 = ts[i], ts[i + 1]
    h = t1 - t0
    s = (tc - t0) / h
    # quintic Hermite with zero acceleration at the knots -> C2 motion, so the
    # head speed has a smooth maximum at impact (no cusp)
    s3 = s ** 3
    s4 = s3 * s
    s5 = s4 * s
    y = ((1 - 10 * s3 + 15 * s4 - 6 * s5) * ys[i] + (s - 6 * s3 + 8 * s4 - 3 * s5) * h * ms[i]
         + (-4 * s3 + 7 * s4 - 3 * s5) * h * ms[i + 1] + (10 * s3 - 15 * s4 + 6 * s5) * ys[i + 1])
    return y


@dataclass
class MotionParams:
    height: float = 1.78          # athlete stature (m)
    speed_scale: float = 1.0      # multiplies impact angular velocities, shortens downswing
    plane_offset_deg: float = 0.0  # added to nominal swing-plane inclination
    path_deg: float = 0.0          # in-to-out (+) / out-to-in (-) rotation of the plane
    tempo_scale: float = 1.0       # multiplies backswing duration
    impact_offset_deg: float = 0.0  # moves impact along the arc (changes attack angle)
    reach_offset_deg: float = 0.0   # toe touch: extra / less hip hinge (flexibility)
    start_delay: float = 0.0        # shifts the whole motion in time


# --------------------------------------------------------------------------- base
class Activity:
    key = ""
    label = ""
    default_fps = 240
    default_shutter = 4000          # 1/s - fast shutter freezes the swing
    default_res = (3840, 2160)      # tags on a full swing need ~25+ px -> 4K at ~4.5 m
    duration = 2.0
    focus = (0, -0.4, 1.0)
    cam_dist = 4.5
    cam_height = 1.2
    tracked_label = "Head"
    is_swing = True

    def __init__(self, mp: MotionParams | None = None):
        self.mp = mp or MotionParams()
        self.P = Proportions(self.mp.height)
        self.body_def: RigidBodyDef = self.make_body_def()
        self.floor_pos = np.array(self.floor_tag_position(), float)

    # to be provided
    def make_body_def(self) -> RigidBodyDef: ...
    def equipment_primitives(self, R, p) -> list: return []
    def floor_tag_position(self): return (0.6, -1.4, 0.0)

    def all_mounts(self):
        return list(self.body_def.mounts) + [floor_mount()]

    # common
    def body_pose_T(self, t):
        """(R, p) of the tagged rigid body in world."""
        raise NotImplementedError

    def tracked_point(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        out = np.zeros((len(t), 3))
        tp = np.asarray(self.body_def.tracked_point, float)
        for i, ti in enumerate(t):
            R, p = self.body_pose_T(ti)
            out[i] = p + R @ tp
        return out

    def floor_T(self):
        """Floor tag pose in world: tag x = +x world, normal = +z."""
        R = np.eye(3)
        return R, self.floor_pos + np.array([0, 0, 0.0005])

    def window(self):
        """Time window containing the part of the motion that is analysed."""
        return 0.0, self.duration


# =========================================================================== swings
class SwingActivity(Activity):
    # nominal parameters, overridden in subclasses
    beta0 = 60.0          # swing plane inclination (deg)
    r_arm = 0.55          # hand-circle radius
    grip_ref = 0.09       # hands reference point distance from butt along equipment
    lead_grip = 0.04
    trail_grip = 0.13
    spine_tilt = 30.0
    knee_flex = 20.0
    stance = 0.5
    torso_k = 0.75
    pelvis_k = 0.45
    one_handed = False
    centre_offset = (0, 0, -0.1)     # swing centre relative to shoulder centre at address
    ground_constrained = False       # golf: plane radius chosen so the head bottoms at z=0

    def __init__(self, mp=None):
        super().__init__(mp)
        self._setup_geometry()
        self._setup_timing()

    # ---- geometry --------------------------------------------------------------
    def _address_pose_centre(self):
        P = self.P
        hip_z = P.ankle_h + P.leg * math.cos(self.knee_flex * D2R / 2) * 0.985
        self.pelvis = np.array([0.0, 0.0, hip_z])
        tilt = self.spine_tilt * D2R
        spine = np.array([0, -math.sin(tilt), math.cos(tilt)])
        sh_c = self.pelvis + spine * P.torso
        if self.one_handed:     # centre at the right shoulder
            sh_c = sh_c + np.array([-P.shoulder_half, 0, 0])
        return sh_c + np.asarray(self.centre_offset, float)

    def _setup_geometry(self):
        mp = self.mp
        self.C = self._address_pose_centre()
        beta = (self.beta0 + mp.plane_offset_deg) * D2R
        self.beta = beta
        Rz = rotz(-mp.path_deg * D2R)
        self.e1 = Rz @ np.array([1.0, 0, 0])
        w = Rz @ np.array([0, math.cos(beta), math.sin(beta)])   # from low point up to centre
        self.e2 = -w
        n = np.cross(self.e1, self.e2)
        self.n_up = n if n[2] > 0 else -n
        Lh = self.head_dist()
        if self.ground_constrained:
            R = self.C[2] / math.sin(beta)
            self.r_a = max(0.35, R - (Lh - self.grip_ref))
        else:
            self.r_a = self.r_arm * (self.P.H / 1.78)
        self.low_point = self.C + self.e2 * (self.r_a + Lh - self.grip_ref)

    def head_dist(self):
        return float(self.body_def.tracked_point[2])

    # ---- timing (subclasses fill self.ka, self.kc, self.kt knot lists) ---------
    def _setup_timing(self):
        raise NotImplementedError

    # ---- kinematics ------------------------------------------------------------
    def angles(self, t):
        t = np.asarray(t, float) - self.mp.start_delay
        pa = hermite(self.ka, t)
        pc = hermite(self.kc, t)
        tau = hermite(self.kt, t) if self.kt else np.zeros_like(pa)
        return pa, pc, tau

    def body_pose_T(self, t):
        pa, pc, tau = (float(a) for a in self.angles(t))
        hands = self.C + self.r_a * (math.cos(pa) * self.e2 + math.sin(pa) * self.e1)
        dir_in = math.cos(pc) * self.e2 + math.sin(pc) * self.e1
        tan_in = -math.sin(pc) * self.e2 + math.cos(pc) * self.e1
        d = normalize(math.cos(tau) * dir_in + math.sin(tau) * self.n_up)
        R = frame_from_zx(d, tan_in)
        butt = hands - d * self.grip_ref
        return R, butt

    def tracked_point(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        pa, pc, tau = self.angles(t)
        e1, e2, nu = self.e1, self.e2, self.n_up
        hands = self.C + self.r_a * (np.cos(pa)[:, None] * e2 + np.sin(pa)[:, None] * e1)
        dir_in = np.cos(pc)[:, None] * e2 + np.sin(pc)[:, None] * e1
        tan_in = -np.sin(pc)[:, None] * e2 + np.cos(pc)[:, None] * e1
        d = normalize(np.cos(tau)[:, None] * dir_in + np.sin(tau)[:, None] * nu)
        x = normalize(tan_in - np.sum(tan_in * d, 1)[:, None] * d)
        y = np.cross(d, x)
        tp = self.body_def.tracked_point
        butt = hands - d * self.grip_ref
        return butt + x * tp[0] + y * tp[1] + d * tp[2]

    def scene(self, t):
        """All drawing primitives + tag plates at time t."""
        R, butt = self.body_pose_T(t)
        pa = float(self.angles(t)[0])
        yaw = float(np.clip(self.torso_k * pa, -110 * D2R, 110 * D2R))
        d = R[:, 2]
        hand_lead = butt + d * self.lead_grip
        hand_trail = butt + d * self.trail_grip
        P = self.P
        feet = (np.array([self.stance / 2, 0.02, P.ankle_h]),
                np.array([-self.stance / 2, 0.02, P.ankle_h]))
        if self.one_handed:
            hands = (self.free_hand(yaw), hand_lead)
        else:
            hands = (hand_lead, hand_trail)           # left = lead (RH athlete)
        pose = build_pose(P, pelvis=self.pelvis, pelvis_yaw=self.pelvis_k * yaw,
                          spine_tilt=self.spine_tilt * D2R, torso_yaw=yaw,
                          feet=feet, hands=hands)
        prims = body_primitives(P, pose) + self.equipment_primitives(R, butt)
        return prims, (R, butt), pose

    def free_hand(self, yaw):
        tilt = self.spine_tilt * D2R
        base = self.pelvis + np.array([0.0, 0.0, 0.0])
        off = rotz(yaw * 0.8) @ np.array([0.30, -0.35, 0.0])
        return base + off + np.array([0, -math.sin(tilt) * 0.3, 0.35])

    def window(self):
        return max(0.0, self.t_top - 0.25 + self.mp.start_delay), min(self.duration, self.t_imp + 0.25 + self.mp.start_delay)

    @property
    def impact_point(self):
        return self.tracked_point([self.t_imp + self.mp.start_delay])[0]


def _box(center, ax, ay, az, hx, hy, hz, color):
    """6 quads of an oriented box."""
    c = np.asarray(center, float)
    out = []
    for sgn, a, b, cax, ha, hb, hc in [(1, ay, az, ax, hy, hz, hx), (-1, ay, az, ax, hy, hz, hx),
                                       (1, ax, az, ay, hx, hz, hy), (-1, ax, az, ay, hx, hz, hy),
                                       (1, ax, ay, az, hx, hy, hz), (-1, ax, ay, az, hx, hy, hz)]:
        fc = c + sgn * cax * hc
        pts = np.array([fc - a * ha - b * hb, fc + a * ha - b * hb,
                        fc + a * ha + b * hb, fc - a * ha + b * hb])
        out.append(("poly", pts, color))
    return out


# --------------------------------------------------------------------------- golf
class GolfSwing(SwingActivity):
    key = "golf"
    label = "Golf swing (7-iron)"
    default_fps = 240
    tracked_label = "Club head"
    beta0 = 58.0
    spine_tilt = 35.0
    knee_flex = 22.0
    stance = 0.42
    torso_k = 0.72
    pelvis_k = 0.45
    grip_ref = 0.085
    lead_grip = 0.04
    trail_grip = 0.13
    ground_constrained = True
    centre_offset = (0, 0, -0.12)
    L = 0.94
    LIE = 62 * D2R
    focus = (0, -0.55, 1.0)
    cam_dist = 4.6

    def _toe(self):
        # toe direction in club frame (sole flat on the ground at address)
        return np.array([0, math.sin(self.LIE), math.cos(self.LIE)])

    def make_body_def(self):
        L = self.L
        toe = np.array([0, math.sin(self.LIE), math.cos(self.LIE)])
        hx = np.array([1.0, 0, 0])
        hup = np.cross(toe, hx)
        hc = np.array([0, 0, L]) + toe * 0.035
        mounts = ring_of_tags([1, 2, 3, 4], 0.33, 0.028, 0.04, "Shaft cube", "Shaft cube")
        mounts += [
            TagMount(5, "Club head - back", tuple(hc - hx * 0.022), (-1, 0, 0), tuple(hup), 0.03, True, "Club head"),
            TagMount(6, "Club head - top line", tuple(hc + hup * 0.026), tuple(hup), tuple(toe), 0.025, True, "Club head"),
            TagMount(7, "Grip end cap", (0, 0, -0.003), (0, 0, -1), (1, 0, 0), 0.025, True, "Grip"),
        ]
        return RigidBodyDef("Golf club", mounts, tuple(hc), "club head",
                            extra=dict(length=L))

    def equipment_primitives(self, R, p):
        L = self.L
        ax = lambda v: p + R @ np.asarray(v, float)
        z = R[:, 2]
        toe = R @ self._toe()
        hx = R[:, 0]
        hup = np.cross(toe, hx)
        out = [("capsule", ax((0, 0, 0)), ax((0, 0, 0.27)), 0.013, 0.011, (40, 40, 40)),
               ("capsule", ax((0, 0, 0.27)), ax((0, 0, L - 0.02)), 0.0055, 0.0045, (190, 190, 195))]
        hc = ax((0, 0, L)) + toe * 0.035
        out += _box(hc, toe, hup, hx, 0.04, 0.024, 0.012, (175, 175, 180))
        # shaft cube adapter
        d1, d2 = (R[:, 0] + R[:, 1]) * 0.7071, (R[:, 1] - R[:, 0]) * 0.7071
        out += _box(ax((0, 0, 0.33)), d1, d2, z, 0.026, 0.026, 0.026, (60, 60, 60))
        return out

    def _setup_timing(self):
        mp = self.mp
        ss = mp.speed_scale
        t_addr = 0.15
        Tb = 0.85 * mp.tempo_scale
        Td = 0.28 / ss
        self.t_top = t_addr + Tb
        self.t_imp = self.t_top + Td
        phi_imp = (-3.0 + mp.impact_offset_deg) * D2R          # ball slightly before low point
        a_top, c_top = -125 * D2R, -232 * D2R
        wc, wa = 35.0 * ss, 11.0 * ss
        a_imp = phi_imp + 7 * D2R                             # hands ahead of the club
        a_end, c_end = 150 * D2R, 290 * D2R
        Tfa = 2.4 * (a_end - a_imp) / wa
        Tfc = 2.4 * (c_end - phi_imp) / wc
        self.ka = [(0, 0, 0), (t_addr, 0, 0), (self.t_top, a_top, 0), (self.t_imp, a_imp, wa),
                   (self.t_imp + Tfa, a_end, 0)]
        self.kc = [(0, 0, 0), (t_addr, 0, 0), (self.t_top, c_top, 0), (self.t_imp, phi_imp, wc),
                   (self.t_imp + Tfc, c_end, 0)]
        self.kt = []
        self.duration = self.t_imp + max(Tfa, Tfc) + 0.15 + mp.start_delay

    def floor_tag_position(self):
        return (0.55, -1.55, 0.0)


# --------------------------------------------------------------------------- baseball
class BaseballSwing(SwingActivity):
    key = "baseball"
    label = "Baseball bat swing"
    default_fps = 240
    tracked_label = "Bat sweet spot"
    beta0 = 22.0
    r_arm = 0.50
    spine_tilt = 12.0
    knee_flex = 25.0
    stance = 0.65
    torso_k = 0.8
    pelvis_k = 0.55
    grip_ref = 0.085
    lead_grip = 0.04
    trail_grip = 0.125
    centre_offset = (0, 0, -0.08)
    L = 0.86
    focus = (0, -0.45, 1.05)
    cam_dist = 4.6

    def make_body_def(self):
        L = self.L
        mounts = ring_of_tags([11, 12, 13, 14], 0.66, 0.037, 0.04, "Barrel sleeve", "Barrel sleeve")
        mounts += ring_of_tags([17, 18, 19, 20], 0.30, 0.022, 0.03, "Handle sleeve", "Handle sleeve")
        mounts += [
            TagMount(15, "Barrel end cap", (0, 0, L + 0.002), (0, 0, 1), (1, 0, 0), 0.04, True, "End caps"),
            TagMount(16, "Knob cap", (0, 0, -0.012), (0, 0, -1), (1, 0, 0), 0.03, True, "End caps"),
        ]
        return RigidBodyDef("Baseball bat", mounts, (0, 0, L - 0.15), "sweet spot", extra=dict(length=L))

    def equipment_primitives(self, R, p):
        L = self.L
        ax = lambda z: p + R[:, 2] * z
        col = (95, 150, 200)
        out = [("capsule", ax(-0.01), ax(0.005), 0.024, 0.024, (60, 90, 120)),
               ("capsule", ax(0.005), ax(0.36), 0.012, 0.014, col),
               ("capsule", ax(0.36), ax(0.60), 0.014, 0.031, col),
               ("capsule", ax(0.60), ax(L - 0.01), 0.032, 0.033, col)]
        d1, d2 = (R[:, 0] + R[:, 1]) * 0.7071, (R[:, 1] - R[:, 0]) * 0.7071
        out += _box(ax(0.66), d1, d2, R[:, 2], 0.035, 0.035, 0.028, (55, 55, 55))
        out += _box(ax(0.30), d1, d2, R[:, 2], 0.02, 0.02, 0.022, (55, 55, 55))
        return out

    def _setup_timing(self):
        mp = self.mp
        ss = mp.speed_scale
        t_load = 0.35 * mp.tempo_scale
        Td = 0.17 / ss
        self.t_top = t_load
        self.t_imp = t_load + Td
        a_load, c_load = -70 * D2R, -140 * D2R
        phi_imp = (12.0 + mp.impact_offset_deg) * D2R
        a_imp = phi_imp + 5 * D2R
        wc, wa = 38.0 * ss, 13.0 * ss
        a_end, c_end = 120 * D2R, 215 * D2R
        Tfa = 2.4 * (a_end - a_imp) / wa
        Tfc = 2.4 * (c_end - phi_imp) / wc
        # small "load" drift before the swing so the bat is never perfectly still
        self.ka = [(0, a_load + 6 * D2R, 0), (t_load, a_load, 0), (self.t_imp, a_imp, wa), (self.t_imp + Tfa, a_end, 0)]
        self.kc = [(0, c_load + 8 * D2R, 0), (t_load, c_load, 0), (self.t_imp, phi_imp, wc), (self.t_imp + Tfc, c_end, 0)]
        self.kt = [(0, 55 * D2R, 0), (t_load, 58 * D2R, 0), (self.t_imp, 0, 0), (self.t_imp + Tfc, 35 * D2R, 0)]
        self.duration = self.t_imp + max(Tfa, Tfc) + 0.15 + mp.start_delay

    def floor_tag_position(self):
        return (0.5, -1.2, 0.0)


# --------------------------------------------------------------------------- pickleball
class PickleballSwing(SwingActivity):
    key = "pickleball"
    default_res = (1920, 1080)      # big face tags - 1080p is enough
    label = "Pickleball forehand drive"
    default_fps = 240
    tracked_label = "Paddle face centre"
    beta0 = 36.0
    r_arm = 0.55
    spine_tilt = 15.0
    knee_flex = 28.0
    stance = 0.55
    torso_k = 0.6
    pelvis_k = 0.5
    grip_ref = 0.06
    lead_grip = 0.06
    trail_grip = 0.06
    one_handed = True
    centre_offset = (0, 0, -0.05)
    L = 0.41
    FACE_Z = 0.27
    focus = (-0.2, -0.45, 1.0)
    cam_dist = 3.8

    def make_body_def(self):
        fz = self.FACE_Z
        mounts = [
            TagMount(21, "Face centre - front", (0.0076, 0, fz), (1, 0, 0), (0, 0, 1), 0.08, True, "Paddle face"),
            TagMount(22, "Face centre - back", (-0.0076, 0, fz), (-1, 0, 0), (0, 0, 1), 0.08, True, "Paddle face"),
            TagMount(23, "Throat - front", (0.0076, 0, 0.165), (1, 0, 0), (0, 0, 1), 0.035, True, "Paddle throat"),
            TagMount(24, "Throat - back", (-0.0076, 0, 0.165), (-1, 0, 0), (0, 0, 1), 0.035, True, "Paddle throat"),
            TagMount(25, "Handle butt cap", (0, 0, -0.002), (0, 0, -1), (1, 0, 0), 0.025, True, "Handle"),
        ]
        return RigidBodyDef("Pickleball paddle", mounts, (0, 0, fz), "paddle face centre", extra=dict(length=self.L))

    def equipment_primitives(self, R, p):
        x, y, z = R[:, 0], R[:, 1], R[:, 2]
        out = [("capsule", p, p + z * 0.135, 0.016, 0.015, (50, 50, 50))]
        # rounded-rectangle face (two sides)
        z0, z1, hw, c = 0.13, 0.41, 0.10, 0.03
        prof = [(-hw + c, z0), (hw - c, z0), (hw, z0 + c), (hw, z1 - c), (hw - c, z1), (-hw + c, z1), (-hw, z1 - c), (-hw, z0 + c)]
        for sgn, col in [(1, (60, 70, 175)), (-1, (55, 60, 150))]:
            pts = np.array([p + y * a + z * b + x * sgn * 0.0075 for a, b in prof])
            out.append(("poly", pts, col))
        return out

    def _setup_timing(self):
        mp = self.mp
        ss = mp.speed_scale
        t0 = 0.2
        Tb = 0.55 * mp.tempo_scale
        Td = 0.25 / ss
        self.t_top = t0 + Tb
        self.t_imp = self.t_top + Td
        phi_imp = (12.0 + mp.impact_offset_deg) * D2R             # low-to-high contact
        a_back, c_back = -80 * D2R, -125 * D2R
        a_imp = phi_imp + 4 * D2R
        wc, wa = 28.0 * ss, 15.0 * ss
        a_end, c_end = 115 * D2R, 140 * D2R
        Tfa = 2.4 * (a_end - a_imp) / wa
        Tfc = 2.4 * (c_end - phi_imp) / wc
        self.ka = [(0, -20 * D2R, 0), (t0, -20 * D2R, 0), (self.t_top, a_back, 0), (self.t_imp, a_imp, wa), (self.t_imp + Tfa, a_end, 0)]
        self.kc = [(0, -20 * D2R, 0), (t0, -20 * D2R, 0), (self.t_top, c_back, 0), (self.t_imp, phi_imp, wc), (self.t_imp + Tfc, c_end, 0)]
        self.kt = []
        self.duration = self.t_imp + max(Tfa, Tfc) + 0.15 + mp.start_delay

    def floor_tag_position(self):
        return (0.6, -1.3, 0.0)


# =========================================================================== toe touch
class ToeTouch(Activity):
    key = "toetouch"
    label = "Toe-touch stretch"
    default_fps = 60
    default_shutter = 500
    default_res = (1920, 1080)
    tracked_label = "Fingertip"
    is_swing = False
    focus = (0, -0.15, 0.75)
    cam_dist = 3.3
    cam_height = 1.0
    TOE_OFFSET = 0.10        # floor tag centre is this far in front of the toe line

    def __init__(self, mp=None):
        super().__init__(mp)
        P = self.P
        mp = self.mp
        self.alpha_max = (108 + mp.reach_offset_deg) * D2R
        ts = mp.tempo_scale
        t1 = 0.5
        t2 = t1 + 1.8 * ts
        t3 = t2 + 1.0
        t4 = t3 + 1.8 * ts
        self.ka = [(0, 0, 0), (t1, 0, 0), (t2, self.alpha_max, 0), (t3, self.alpha_max, 0), (t4, 0, 0)]
        self.t_phases = (t1, t2, t3, t4)
        self.duration = t4 + 0.5 + mp.start_delay
        self.toe_y = 0.02 - P.foot * 0.85 - 0.01
        self.floor_pos = np.array([0.0, self.toe_y - self.TOE_OFFSET, 0.0])

    def make_body_def(self):
        r = 0.032
        mounts = [
            TagMount(31, "Wrist band - outer", (r, 0, -0.03), (1, 0, 0), (0, 0, -1), 0.03, True, "Wrist band"),
            TagMount(32, "Wrist band - thumb side", (0, -r, -0.03), (0, -1, 0), (0, 0, -1), 0.03, True, "Wrist band"),
            TagMount(33, "Wrist band - pinky side", (0, r, -0.03), (0, 1, 0), (0, 0, -1), 0.03, True, "Wrist band"),
        ]
        return RigidBodyDef("Right wrist", mounts, (0, 0, self.P.hand), "fingertip")

    def alpha(self, t):
        return hermite(self.ka, np.asarray(t, float) - self.mp.start_delay)

    def _pose(self, t):
        P = self.P
        a = float(self.alpha(t))
        b = a / self.alpha_max if self.alpha_max > 0 else 0
        knee = 6 * D2R
        hip_z = P.ankle_h + P.leg * math.cos(knee / 2) * 0.995 - 0.03 * b
        pelvis = np.array([0.0, 0.16 * math.sin(a * 0.9), hip_z])
        tilt = a
        spine = np.array([0, -math.sin(tilt), math.cos(tilt)])
        sh_c = pelvis + spine * P.torso
        right = np.array([-1.0, 0, 0])
        arm_len = (P.upper_arm + P.forearm) * 0.985
        hands = []
        for side in (-1, 1):            # left (+x), right (-x)
            sh = sh_c + right * side * P.shoulder_half
            hang = normalize(np.array([0, -0.05, -1.0]) + (-right * side) * 0.0)
            hang_body = normalize(-spine * 0.15 + np.array([0, 0, -1.0]))
            toe_pt = np.array([sh[0] * 0.6, self.toe_y + 0.02, 0.02])
            reach = normalize(toe_pt - sh)
            d = normalize((1 - b) * hang_body + b * reach)
            hands.append(sh + d * arm_len)
        feet = (np.array([0.11, 0.02, P.ankle_h]), np.array([-0.11, 0.02, P.ankle_h]))
        pose = build_pose(P, pelvis=pelvis, pelvis_yaw=0, spine_tilt=tilt, torso_yaw=0,
                          feet=feet, hands=(hands[0], hands[1]))
        return pose

    def body_pose_T(self, t):
        pose = self._pose(t)
        j = pose.joints
        z = normalize(j["wrR"] - j["elR"])
        R = frame_from_zx(z, np.array([-1.0, 0, 0]))
        return R, j["wrR"].copy()

    def scene(self, t):
        pose = self._pose(t)
        R, p = self.body_pose_T(t)
        prims = body_primitives(self.P, pose)
        # wrist band
        prims.append(("capsule", p - R[:, 2] * 0.045, p - R[:, 2] * 0.015, 0.034, 0.034, (50, 50, 50)))
        return prims, (R, p), pose

    def window(self):
        return 0.0, self.duration


ACTIVITIES = {cls.key: cls for cls in (GolfSwing, BaseballSwing, PickleballSwing, ToeTouch)}
ACTIVITY_LABELS = {k: v.label for k, v in ACTIVITIES.items()}


def make_activity(key, mp=None) -> Activity:
    return ACTIVITIES[key](mp)


# =========================================================================== cameras
CAMERA_PRESETS = [
    # name, horizontal direction from focus toward camera, height offset
    ("Front (face-on)", (0, -1), 0.0),
    ("Side, trail (down-the-line)", (-1, 0), 0.15),
    ("Side, target", (1, 0), 0.15),
    ("Front-45 trail", (-0.7071, -0.7071), 0.1),
    ("Front-45 target", (0.7071, -0.7071), 0.1),
    ("Behind", (0, 1), 0.15),
    ("Overhead", None, 0.0),
]
CAMERA_NAMES = [c[0] for c in CAMERA_PRESETS]


def make_camera(act: Activity, name, width=1920, height=1080, hfov=60.0, orbit=None):
    """orbit = (azimuth_deg, elevation_deg, distance) for the free camera."""
    F = np.asarray(act.focus, float)
    D = act.cam_dist * (60.0 / hfov) ** 0.85 if hfov != 60.0 else act.cam_dist
    if name == "Free orbit" and orbit is not None:
        az, el, dist = orbit
        az, el = az * D2R, el * D2R
        dvec = np.array([math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el)])
        eye = F + dvec * dist
        up = (0, 0, 1) if abs(el) < 85 * D2R else (0, 1, 0)
        return Camera.look_at(name, eye, F, width, height, hfov, up)
    for n, hdir, dh in CAMERA_PRESETS:
        if n == name:
            if hdir is None:
                eye = np.array([F[0], F[1], 0]) + np.array([0, 0.001, D * 1.0 + 0.2])
                return Camera.look_at(name, eye, (F[0], F[1], 0.4), width, height, hfov, up=(0, 1, 0))
            eye = F + np.array([hdir[0] * D, hdir[1] * D, act.cam_height + dh - F[2]])
            return Camera.look_at(name, eye, F, width, height, hfov)
    raise KeyError(name)
