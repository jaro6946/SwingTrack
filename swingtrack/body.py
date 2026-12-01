"""Wooden-mannequin body: proportions, simple posing, 2-link IK and the list of
drawing primitives (capsules / spheres) the renderer uses."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geometry import normalize, rot_axis


@dataclass
class Proportions:
    H: float = 1.78

    # Segment lengths as fractions of stature (Drillis & Contini style)
    @property
    def upper_arm(self): return 0.186 * self.H
    @property
    def forearm(self): return 0.146 * self.H
    @property
    def hand(self): return 0.108 * self.H
    @property
    def thigh(self): return 0.245 * self.H
    @property
    def shank(self): return 0.246 * self.H
    @property
    def ankle_h(self): return 0.039 * self.H
    @property
    def foot(self): return 0.135 * self.H
    @property
    def torso(self): return 0.288 * self.H        # hip-joint centre -> shoulder line
    @property
    def neck(self): return 0.052 * self.H
    @property
    def head_r(self): return 0.062 * self.H
    @property
    def shoulder_half(self): return 0.116 * self.H
    @property
    def hip_half(self): return 0.055 * self.H

    @property
    def leg(self): return self.thigh + self.shank


def ik_two_link(root, target, l1, l2, pole):
    """Returns the middle joint (elbow/knee).  If the target is out of reach the
    limb is straightened toward it (the wooden doll just stretches a bit)."""
    root = np.asarray(root, float)
    target = np.asarray(target, float)
    d = target - root
    L = np.linalg.norm(d)
    if L < 1e-6:
        return root + normalize(pole) * l1
    dn = d / L
    if L >= l1 + l2 - 1e-6:
        return root + dn * (L * l1 / (l1 + l2))
    L = max(L, abs(l1 - l2) + 1e-6)
    a = (l1 * l1 + L * L - l2 * l2) / (2 * L)
    h = math.sqrt(max(l1 * l1 - a * a, 0))
    p = np.asarray(pole, float) - np.dot(pole, dn) * dn
    if np.linalg.norm(p) < 1e-9:
        p = np.cross(dn, [0, 0, 1.0])
    p = normalize(p)
    return root + dn * a + p * h


@dataclass
class BodyPose:
    joints: dict           # name -> 3-vector
    torso_right: np.ndarray
    facing: np.ndarray


def build_pose(P: Proportions, *, pelvis, pelvis_yaw, spine_tilt, torso_yaw,
               feet, hands, facing0=(0, -1, 0), head_offset=None, elbow_poles=None):
    """Pose the doll.

    pelvis      : pelvis (hip-joint centre) position
    pelvis_yaw  : rad, rotation of the hip line about world z
    spine_tilt  : rad, forward bend of the spine toward the facing direction
    torso_yaw   : rad, rotation of the shoulders about world z (before tilt)
    feet        : (left_ankle, right_ankle) positions
    hands       : (left_wrist, right_wrist) positions
    """
    up = np.array([0, 0, 1.0])
    f0 = normalize(np.asarray(facing0, float))
    right0 = np.cross(f0, up)                       # athlete's right
    pelvis = np.asarray(pelvis, float)

    Rp = rot_axis(up, pelvis_yaw)
    hip_r = Rp @ right0
    hipL = pelvis - hip_r * P.hip_half
    hipR = pelvis + hip_r * P.hip_half

    # Spine: tilt forward about the athlete's right axis, then twist shoulders
    Rt = rot_axis(right0, -spine_tilt)               # rotates up toward facing
    spine = Rt @ up
    tor_right = Rt @ (rot_axis(up, torso_yaw) @ right0)
    tor_fwd = np.cross(up, tor_right)
    tor_fwd = Rt @ (rot_axis(up, torso_yaw) @ f0)

    sh_c = pelvis + spine * P.torso
    shL = sh_c - tor_right * P.shoulder_half
    shR = sh_c + tor_right * P.shoulder_half
    neck_top = sh_c + spine * P.neck
    head = neck_top + spine * (P.head_r * 0.9)
    if head_offset is not None:
        head = head + head_offset
    chest = pelvis + spine * (P.torso * 0.62)

    lw, rw = (np.asarray(h, float) for h in hands)
    if elbow_poles is None:
        poleL = -tor_right * 0.6 - spine * 0.8 + tor_fwd * 0.2
        poleR = tor_right * 0.6 - spine * 0.8 + tor_fwd * 0.2
    else:
        poleL, poleR = elbow_poles
    elL = ik_two_link(shL, lw, P.upper_arm, P.forearm, poleL)
    elR = ik_two_link(shR, rw, P.upper_arm, P.forearm, poleR)

    la, ra = (np.asarray(f, float) for f in feet)
    knee_pole = normalize(f0 * 1.0 + up * 0.1)
    knL = ik_two_link(hipL, la, P.thigh, P.shank, knee_pole + -right0 * 0.15)
    knR = ik_two_link(hipR, ra, P.thigh, P.shank, knee_pole + right0 * 0.15)
    toeL = la + f0 * P.foot * 0.85 + np.array([0, 0, -P.ankle_h * 0.6])
    toeR = ra + f0 * P.foot * 0.85 + np.array([0, 0, -P.ankle_h * 0.6])

    # hands: mitten extends along forearm
    handL = lw + normalize(lw - elL) * P.hand * 0.45
    handR = rw + normalize(rw - elR) * P.hand * 0.45

    j = dict(pelvis=pelvis, hipL=hipL, hipR=hipR, chest=chest, sh_c=sh_c,
             shL=shL, shR=shR, neck=neck_top, head=head, elL=elL, elR=elR,
             wrL=lw, wrR=rw, handL=handL, handR=handR, knL=knL, knR=knR,
             anL=la, anR=ra, toeL=toeL, toeR=toeR)
    return BodyPose(j, tor_right, tor_fwd)


WOOD = (125, 178, 222)       # BGR light wood - one tone, the 3-D shading does the rest


def body_primitives(P: Proportions, pose: BodyPose):
    """Simple artist's-mannequin: capsules ('capsule', p0, p1, r0, r1, color) and
    ball joints ('sphere', c, r, color), all one wood tone."""
    j = pose.joints
    H = P.H
    s = []
    cap = lambda a, b, r0, r1=None: s.append(("capsule", j[a], j[b], r0, r1 or r0, WOOD))
    sph = lambda a, r: s.append(("sphere", j[a], r, WOOD))

    # torso: pelvis block, rib cage, shoulder yoke, neck, head
    cap("pelvis", "chest", 0.072 * H, 0.068 * H)
    s.append(("capsule", j["chest"], j["sh_c"] - (j["sh_c"] - j["chest"]) * 0.1, 0.082 * H, 0.078 * H, WOOD))
    cap("hipL", "hipR", 0.058 * H)
    cap("shL", "shR", 0.038 * H)
    cap("sh_c", "neck", 0.024 * H)
    s.append(("sphere", j["head"], P.head_r, WOOD))
    for side in "LR":
        # arm, forearm, mitten hand
        cap("sh" + side, "el" + side, 0.027 * H, 0.023 * H)
        cap("el" + side, "wr" + side, 0.022 * H, 0.018 * H)
        s.append(("capsule", j["wr" + side], j["hand" + side], 0.02 * H, 0.019 * H, WOOD))
        # thigh, shin, foot
        cap("hip" + side, "kn" + side, 0.042 * H, 0.031 * H)
        cap("kn" + side, "an" + side, 0.029 * H, 0.021 * H)
        cap("an" + side, "toe" + side, 0.021 * H, 0.019 * H)
        # ball joints (slightly proud of the limbs, like a real mannequin)
        sph("sh" + side, 0.031 * H)
        sph("el" + side, 0.025 * H)
        sph("kn" + side, 0.033 * H)
    return s
