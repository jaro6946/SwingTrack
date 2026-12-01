"""Basic 3D geometry + pinhole camera model.

World frame convention (used everywhere in the simulation):
    +z  up
    +x  target direction (ball flight / toward pitcher / toward net)
    The athlete stands at the origin facing -y, so the ball / plate is at -y
    and the athlete's left side points to +x (right-handed athlete).

Camera frame is the OpenCV convention: x right, y down, z forward.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


def normalize(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n < 1e-12, 1.0, n)


def rot_axis(axis, ang):
    """Rotation matrix about unit axis by angle (rad) - Rodrigues."""
    a = normalize(axis)
    x, y, z = a
    c, s = math.cos(ang), math.sin(ang)
    C = 1 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def rotz(a):
    return rot_axis((0, 0, 1), a)


def rotx(a):
    return rot_axis((1, 0, 0), a)


def roty(a):
    return rot_axis((0, 1, 0), a)


def frame_from_zx(z, x_hint):
    """Right-handed rotation whose columns are (x, y, z) with z exactly along
    `z` and x as close as possible to `x_hint`."""
    z = normalize(z)
    x = np.asarray(x_hint, float) - np.dot(x_hint, z) * z
    if np.linalg.norm(x) < 1e-9:
        alt = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
        x = alt - np.dot(alt, z) * z
    x = normalize(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inv_T(T):
    R = T[:3, :3]
    t = T[:3, 3]
    return make_T(R.T, -R.T @ t)


def apply_T(T, P):
    P = np.asarray(P, float)
    return P @ T[:3, :3].T + T[:3, 3]


def rot_angle_between(R1, R2):
    """Geodesic angle (rad) between two rotation matrices."""
    c = (np.trace(R1.T @ R2) - 1) / 2
    return math.acos(max(-1.0, min(1.0, c)))


def rotation_mean(Rs):
    """Approximate mean rotation (chordal L2 mean via SVD)."""
    M = np.sum(Rs, axis=0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def random_rotation_small(rng, sigma_rad):
    """Random rotation with angle ~ N(0, sigma) about a random axis."""
    if sigma_rad <= 0:
        return np.eye(3)
    axis = normalize(rng.normal(size=3))
    return rot_axis(axis, rng.normal(0, sigma_rad))


@dataclass
class Camera:
    name: str
    K: np.ndarray            # 3x3 intrinsics
    R: np.ndarray            # world -> camera rotation
    C: np.ndarray            # camera centre in world
    width: int
    height: int
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))

    # ---------------------------------------------------------------- build
    @staticmethod
    def intrinsics(width, height, hfov_deg):
        f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
        return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])

    @classmethod
    def look_at(cls, name, eye, target, width=1920, height=1080, hfov_deg=60.0,
                up=(0, 0, 1)):
        eye = np.asarray(eye, float)
        f = normalize(np.asarray(target, float) - eye)
        up = np.asarray(up, float)
        r = np.cross(f, up)
        if np.linalg.norm(r) < 1e-6:          # looking straight along up
            r = np.cross(f, np.array([0, 1.0, 0]))
        r = normalize(r)
        d = np.cross(f, r)
        R = np.vstack([r, d, f])
        return cls(name, cls.intrinsics(width, height, hfov_deg), R, eye, width, height)

    # ---------------------------------------------------------------- props
    @property
    def fx(self):
        return self.K[0, 0]

    @property
    def T_cam_world(self):
        return make_T(self.R, -self.R @ self.C)

    @property
    def T_world_cam(self):
        return make_T(self.R.T, self.C)

    # ---------------------------------------------------------------- ops
    def to_cam(self, Pw):
        return (np.asarray(Pw, float) - self.C) @ self.R.T

    def project(self, Pw):
        """Returns (uv Nx2, z N). Points behind camera get z<=0."""
        Pc = self.to_cam(Pw)
        z = Pc[..., 2]
        zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
        u = self.K[0, 0] * Pc[..., 0] / zs + self.K[0, 2]
        v = self.K[1, 1] * Pc[..., 1] / zs + self.K[1, 2]
        return np.stack([u, v], -1), z

    def scaled(self, width, height):
        s = width / self.width
        K = self.K.copy()
        K[:2] *= s
        return Camera(self.name, K, self.R.copy(), self.C.copy(), width, height, self.dist.copy())

    def perturbed(self, rng, pos_sigma=0.0, rot_sigma_deg=0.0, f_sigma_frac=0.0):
        """A copy with random pose / focal-length error (models imperfect
        knowledge of where the camera really is)."""
        C = self.C + (rng.normal(0, pos_sigma, 3) if pos_sigma > 0 else 0)
        dR = random_rotation_small(rng, math.radians(rot_sigma_deg))
        R = dR @ self.R
        K = self.K.copy()
        if f_sigma_frac > 0:
            k = 1 + rng.normal(0, f_sigma_frac)
            K[0, 0] *= k
            K[1, 1] *= k
        return Camera(self.name, K, R, C, self.width, self.height, self.dist.copy())
