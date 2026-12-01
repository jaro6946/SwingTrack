"""Small software renderer (OpenCV drawing + perspective-warped tag textures).

Per-pixel shaded capsules/spheres/polygons with a z-buffer - good enough to give the AprilTag
detector realistic pixels: perspective, foreshortening, sub-pixel edges,
motion blur, rolling shutter, lighting changes, partial occlusion and noise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Camera, normalize
from .tags import tag_mips

SHIFT = 4
SCALE = 1 << SHIFT
NEAR = 0.05
LIGHT = normalize(np.array([0.35, -0.5, 0.8]))
SCREEN_LIGHT = normalize(np.array([-0.45, -0.9]))   # highlight offset direction in image


@dataclass
class EnvParams:
    brightness: float = 1.0       # global gain
    gradient: float = 0.0         # left->right lighting gradient (fraction)
    occlusion_prob: float = 0.0   # per tag, per frame
    noise_sigma: float = 1.5      # gray levels (sensor noise)
    exposure: float = 1 / 1000    # s (motion blur)
    rolling_shutter: float = 0.0  # s, sensor read-out time top->bottom
    blur: bool = True


THEMES = {
    "golf": dict(sky_top=(235, 200, 160), sky_bot=(245, 230, 210), floor=(70, 140, 70), line=(60, 120, 60),
                 mat=(40, 95, 45)),
    "baseball": dict(sky_top=(235, 200, 160), sky_bot=(245, 230, 210), floor=(95, 140, 175), line=(80, 120, 150),
                     mat=(225, 225, 225)),
    "pickleball": dict(sky_top=(200, 190, 180), sky_bot=(225, 220, 215), floor=(150, 95, 50), line=(235, 235, 235),
                       mat=(120, 140, 60)),
    "toetouch": dict(sky_top=(215, 215, 210), sky_bot=(230, 230, 228), floor=(120, 165, 200), line=(100, 140, 175),
                     mat=(110, 80, 140)),
}


def _clip_poly_near(Pc):
    """Sutherland-Hodgman clip of a camera-space polygon against z=NEAR."""
    out = []
    n = len(Pc)
    for i in range(n):
        a, b = Pc[i], Pc[(i + 1) % n]
        ina, inb = a[2] >= NEAR, b[2] >= NEAR
        if ina:
            out.append(a)
        if ina != inb:
            s = (NEAR - a[2]) / (b[2] - a[2])
            out.append(a + s * (b - a))
    return np.array(out) if out else np.zeros((0, 3))


class Renderer:
    def __init__(self, act, camera: Camera, mounts, floor_mount=None):
        """mounts: list of TagMount on the activity's rigid body that are enabled.
        floor_mount: TagMount for the ground tag or None."""
        self.act = act
        self.cam = camera
        self.mounts = list(mounts)
        self.floor_mount = floor_mount
        self.theme = THEMES.get(act.key, THEMES["golf"])
        self._K = camera.K
        self.background = self._render_background()
        self.last_tag_quads = []

    # ------------------------------------------------------------------ projection
    def _proj_cam(self, Pc):
        z = Pc[..., 2]
        u = self._K[0, 0] * Pc[..., 0] / z + self._K[0, 2]
        v = self._K[1, 1] * Pc[..., 1] / z + self._K[1, 2]
        return np.stack([u, v], -1)

    def _fx(self, pts):
        return np.round(np.asarray(pts) * SCALE).astype(np.int32)

    # ------------------------------------------------------------------ background
    def _render_background(self):
        W, H = self.cam.width, self.cam.height
        th = self.theme
        top = np.array(th["sky_top"], np.float32)
        bot = np.array(th["sky_bot"], np.float32)
        a = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        img = np.ascontiguousarray(np.broadcast_to(top * (1 - a) + bot * a, (H, W, 3))).astype(np.uint8)
        # floor
        S = 30.0
        floor = np.array([[-S, -S, 0], [S, -S, 0], [S, S, 0], [-S, S, 0]], float)
        self._fill_world_poly(img, floor, th["floor"], shade=False)
        # grid lines every metre
        for k in range(-12, 13):
            self._world_line(img, (k, -12, 0), (k, 12, 0), th["line"], 0.012)
            self._world_line(img, (-12, k, 0), (12, k, 0), th["line"], 0.012)
        key = self.act.key
        if key == "golf":
            self._fill_world_poly(img, np.array([[-0.9, -1.6, 0.001], [0.9, -1.6, 0.001], [0.9, 0.6, 0.001], [-0.9, 0.6, 0.001]]), th["mat"], shade=False)
            lp = getattr(self.act, "low_point", None)
            if lp is not None:
                self._world_sphere(img, np.array([lp[0] + 0.03, lp[1], 0.021]), 0.021, (245, 245, 245))
        elif key == "baseball":
            lp = getattr(self.act, "low_point", np.array([0, -0.9, 0]))
            cx, cy = 0.0, lp[1] - 0.05
            plate = np.array([[cx - 0.215, cy + 0.0, 0.002], [cx + 0.215, cy + 0.0, 0.002], [cx + 0.215, cy - 0.215, 0.002],
                              [cx, cy - 0.43, 0.002], [cx - 0.215, cy - 0.215, 0.002]])
            self._fill_world_poly(img, plate, th["mat"], shade=False)
        elif key == "pickleball":
            for x0 in (-3.0, 3.0):
                self._world_line(img, (x0, -6, 0.001), (x0, 6, 0.001), th["line"], 0.05)
            self._world_line(img, (-6, -2.1, 0.001), (6, -2.1, 0.001), th["line"], 0.05)
        elif key == "toetouch":
            self._fill_world_poly(img, np.array([[-0.45, -0.95, 0.001], [0.45, -0.95, 0.001], [0.45, 0.5, 0.001], [-0.45, 0.5, 0.001]]), th["mat"], shade=False)
        if self.floor_mount is not None:
            R, p = self.act.floor_T()
            plate = self.floor_mount.plate_body() @ R.T + p
            self._draw_tag(img, plate, self.floor_mount.tag_id)
        return img

    # ------------------------------------------------------------------ primitives
    def _fill_world_poly(self, img, Pw, color, shade=True):
        Pc = self.cam.to_cam(Pw)
        if shade:
            n = normalize(np.cross(Pw[1] - Pw[0], Pw[2] - Pw[0]))
            k = 0.5 + 0.5 * abs(float(np.dot(n, LIGHT)))
            color = tuple(float(c) * k for c in color)
        Pc = _clip_poly_near(Pc)
        if len(Pc) < 3:
            return
        uv = self._proj_cam(Pc)
        if not np.all(np.isfinite(uv)) or np.abs(uv).max() > 1e6:
            uv = np.clip(uv, -1e6, 1e6)
        cv2.fillPoly(img, [self._fx(uv)], color, cv2.LINE_AA, SHIFT)

    def _world_line(self, img, a, b, color, width):
        a, b = self.cam.to_cam(np.array([a, b], float))
        if a[2] < NEAR and b[2] < NEAR:
            return
        if a[2] < NEAR:
            a = a + (NEAR - a[2]) / (b[2] - a[2]) * (b - a)
        if b[2] < NEAR:
            b = b + (NEAR - b[2]) / (a[2] - b[2]) * (a - b)
        uv = self._proj_cam(np.array([a, b]))
        if np.abs(uv).max() > 1e6:
            return
        z = (a[2] + b[2]) / 2
        th = max(1, int(round(self._K[0, 0] * width / max(z, 0.1))))
        cv2.line(img, tuple(self._fx(uv[0])), tuple(self._fx(uv[1])), color, min(th, 6), cv2.LINE_AA, SHIFT)

    def _world_sphere(self, img, c, r, color):
        cc = self.cam.to_cam(c[None])[0]
        if cc[2] < NEAR + r:
            return
        uv = self._proj_cam(cc)
        rp = self._K[0, 0] * r / cc[2]
        dark = tuple(float(x) * 0.62 for x in color)
        lite = tuple(min(255.0, float(x) * 1.08) for x in color)
        cv2.circle(img, tuple(self._fx(uv)), max(1, int(rp * SCALE)), dark, -1, cv2.LINE_AA, SHIFT)
        if rp > 2:
            off = SCREEN_LIGHT * rp * 0.25
            cv2.circle(img, tuple(self._fx(uv + off)), max(1, int(rp * 0.68 * SCALE)), lite, -1, cv2.LINE_AA, SHIFT)

    def _capsule(self, img, p0, p1, r0, r1, color):
        a, b = self.cam.to_cam(np.array([p0, p1], float))
        if a[2] < NEAR and b[2] < NEAR:
            return
        if a[2] < NEAR:
            a = a + (NEAR - a[2]) / (b[2] - a[2]) * (b - a)
        if b[2] < NEAR:
            b = b + (NEAR - b[2]) / (a[2] - b[2]) * (a - b)
        ua, ub = self._proj_cam(np.array([a, b]))
        ra = self._K[0, 0] * r0 / a[2]
        rb = self._K[0, 0] * r1 / b[2]
        dark = tuple(float(x) * 0.62 for x in color)
        lite = tuple(min(255.0, float(x) * 1.06) for x in color)
        self._capsule2d(img, ua, ub, ra, rb, dark)
        if max(ra, rb) > 1.5:
            off = SCREEN_LIGHT * 0.25
            self._capsule2d(img, ua + off * ra, ub + off * rb, ra * 0.62, rb * 0.62, lite)

    def _capsule2d(self, img, ua, ub, ra, rb, color):
        d = ub - ua
        L = float(np.hypot(*d))
        if L < 1e-6:
            cv2.circle(img, tuple(self._fx(ua)), max(1, int(max(ra, rb) * SCALE)), color, -1, cv2.LINE_AA, SHIFT)
            return
        n = np.array([-d[1], d[0]]) / L
        quad = np.array([ua + n * ra, ub + n * rb, ub - n * rb, ua - n * ra])
        cv2.fillConvexPoly(img, self._fx(quad), color, cv2.LINE_AA, SHIFT)
        cv2.circle(img, tuple(self._fx(ua)), max(1, int(ra * SCALE)), color, -1, cv2.LINE_AA, SHIFT)
        cv2.circle(img, tuple(self._fx(ub)), max(1, int(rb * SCALE)), color, -1, cv2.LINE_AA, SHIFT)

    # ------------------------------------------------------------------ shaded 3-D primitives (z-buffered)
    def _light_cam(self):
        """Light / sky directions in camera coordinates (cached per camera)."""
        if getattr(self, "_lc_R", None) is not self.cam.R:
            self._lc = (self.cam.R @ LIGHT).astype(np.float32)
            self._up = (self.cam.R @ np.array([0.0, 0.0, 1.0])).astype(np.float32)
            hv = self._lc + np.array([0, 0, -1], np.float32)
            self._hv = (hv / np.linalg.norm(hv)).astype(np.float32)
            self._lc_R = self.cam.R
        return self._lc, self._up, self._hv

    def _shade(self, nx, ny, nz, color, gloss=0.22, shininess=24.0):
        """Lambert key light + sky/ground ambient + camera fill + soft specular.
        n is the camera-space unit normal (arrays). Returns (...,3) float32 BGR."""
        L, U, Hv = self._light_cam()
        ndl = np.maximum(nx * L[0] + ny * L[1] + nz * L[2], 0)
        sky = 0.5 + 0.5 * (nx * U[0] + ny * U[1] + nz * U[2])          # 1 facing up, 0 facing down
        fill = np.maximum(-nz, 0)                                       # faces toward the camera
        k = 0.34 + 0.18 * sky + 0.12 * fill + 0.62 * ndl
        spec = np.clip(nx * Hv[0] + ny * Hv[1] + nz * Hv[2], 0, 1) ** shininess * (255.0 * gloss)
        col = np.asarray(color, np.float32)
        return k[..., None] * col + spec[..., None]

    def _composite(self, img, zb, x0, y0, cov, depth, normals, color, gloss, shininess=24.0):
        """Shade (only the visible pixels) and write a fragment block through the
        z-buffer with anti-aliased coverage. normals: (nx, ny, nz) arrays or scalars."""
        zr = zb[y0:y0 + cov.shape[0], x0:x0 + cov.shape[1]]
        win = (cov > 0) & (depth < zr)
        if not win.any():
            return
        n = [v[win] if np.ndim(v) else v for v in normals]
        rgb = self._shade(*n, color, gloss, shininess)
        if rgb.ndim == 1:
            rgb = rgb[None]
        ir = img[y0:y0 + cov.shape[0], x0:x0 + cov.shape[1]]
        c = cov[win][:, None]
        ir[win] = np.clip(ir[win] * (1 - c) + rgb * c + 0.5, 0, 255).astype(np.uint8)
        solid = win & (cov >= 0.5)
        zr[solid] = depth[solid]

    def _roi(self, lo, hi):
        H, W = self.cam.height, self.cam.width
        x0, y0 = max(int(math.floor(lo[0])), 0), max(int(math.floor(lo[1])), 0)
        x1, y1 = min(int(math.ceil(hi[0])) + 1, W), min(int(math.ceil(hi[1])) + 1, H)
        if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) > 40e6:
            return None
        return x0, y0, x1, y1

    def _shaded_capsule(self, img, zb, p0, p1, r0, r1, color, gloss=0.22):
        """Tapered capsule (or sphere when p0==p1) as a per-pixel shaded impostor:
        exact silhouette, cylinder/sphere normals and depth -> proper occlusion."""
        a, b = self.cam.to_cam(np.array([p0, p1], float))
        if a[2] < NEAR and b[2] < NEAR:
            return
        if a[2] < NEAR:
            a = a + (NEAR - a[2]) / (b[2] - a[2]) * (b - a)
        if b[2] < NEAR:
            b = b + (NEAR - b[2]) / (a[2] - b[2]) * (a - b)
        ua, ub = self._proj_cam(np.array([a, b]))
        f = self._K[0, 0]
        ra, rb = f * r0 / a[2], f * r1 / b[2]
        if not np.all(np.isfinite([ua, ub])) or max(ra, rb) < 0.3:
            return
        rm = max(ra, rb) + 1
        roi = self._roi(np.minimum(ua, ub) - rm, np.maximum(ua, ub) + rm)
        if roi is None:
            return
        x0, y0, x1, y1 = roi
        xs = np.arange(x0, x1, dtype=np.float32) - np.float32(ua[0])
        ys = np.arange(y0, y1, dtype=np.float32)[:, None] - np.float32(ua[1])
        d = (ub - ua).astype(np.float32)
        L2 = float(d @ d)
        if L2 > 1e-9:
            t = np.clip((xs * d[0] + ys * d[1]) / L2, 0, 1)
        else:
            t = np.zeros((y1 - y0, x1 - x0), np.float32)
        qx = xs - t * d[0]
        qy = ys - t * d[1]
        r = np.float32(ra) + t * np.float32(rb - ra)
        dist2 = qx * qx + qy * qy
        cov = np.clip(r - np.sqrt(dist2) + 0.5, 0, 1)
        if not (cov > 0).any():
            return
        h = np.sqrt(np.maximum(r * r - dist2, 0))
        inv = 1.0 / np.maximum(r, 1e-3)
        nx, ny, nz = qx * inv, qy * inv, -h * inv
        rw = np.float32(r0) + t * np.float32(r1 - r0)
        depth = np.float32(a[2]) + t * np.float32(b[2] - a[2]) + nz * rw
        self._composite(img, zb, x0, y0, cov, depth, (nx, ny, nz), color, gloss)

    def _plane_depth(self, n_c, P0_c, x0, y0, x1, y1):
        """Camera-space z of a plane at each pixel centre of a ROI."""
        K = self._K
        dx = (np.arange(x0, x1, dtype=np.float32) - K[0, 2]) / K[0, 0]
        dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - K[1, 2]) / K[1, 1]
        den = n_c[0] * dx + n_c[1] * dy + n_c[2]
        den = np.where(np.abs(den) < 1e-6, 1e-6, den)
        return (np.float32(n_c @ P0_c) / den).astype(np.float32)

    def _shaded_poly(self, img, zb, Pw, color, gloss=0.12):
        """Flat planar polygon (equipment faces) through the z-buffer."""
        Pc = self.cam.to_cam(Pw)
        n = np.cross(Pc[1] - Pc[0], Pc[2] - Pc[0])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            return
        n = n / nn
        if n @ Pc.mean(0) > 0:          # make it face the camera
            n = -n
        P0 = Pc[0].copy()
        Pc = _clip_poly_near(Pc)
        if len(Pc) < 3:
            return
        uv = self._proj_cam(Pc)
        if not np.all(np.isfinite(uv)):
            return
        roi = self._roi(uv.min(0) - 1, uv.max(0) + 1)
        if roi is None:
            return
        x0, y0, x1, y1 = roi
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [self._fx(uv - [x0, y0])], 255, cv2.LINE_AA, SHIFT)
        cov = m.astype(np.float32) * (1 / 255)
        depth = self._plane_depth(n, P0, x0, y0, x1, y1)
        self._composite(img, zb, x0, y0, cov, depth, tuple(np.float32(v) for v in n), color, gloss, 12.0)

    def _draw_tag(self, img, plate_w, tag_id, back_color=(200, 200, 200), zb=None):
        """plate_w: 4x3 world corners TL, TR, BR, BL of the printed plate.
        zb: optional z-buffer - parts of the tag behind the athlete/equipment are hidden."""
        n = np.cross(plate_w[3] - plate_w[0], plate_w[1] - plate_w[0])
        n = normalize(n)
        ctr = plate_w.mean(0)
        if np.dot(n, self.cam.C - ctr) <= 0:
            if zb is not None:
                self._shaded_poly(img, zb, plate_w, back_color)
            else:
                self._fill_world_poly(img, plate_w, back_color)
            return None
        Pc = self.cam.to_cam(plate_w)
        if np.any(Pc[:, 2] < NEAR):
            return None
        uv = self._proj_cam(Pc)
        H, W = img.shape[:2]
        x0, y0 = np.floor(uv.min(0)).astype(int) - 2
        x1, y1 = np.ceil(uv.max(0)).astype(int) + 2
        if x1 < 0 or y1 < 0 or x0 >= W or y0 >= H:
            return None
        if (x1 - x0) > 4 * W or (y1 - y0) > 4 * H:
            return None
        side = max(np.linalg.norm(uv[1] - uv[0]), np.linalg.norm(uv[3] - uv[0]),
                   np.linalg.norm(uv[2] - uv[1]), np.linalg.norm(uv[2] - uv[3]))
        k = 0.55 + 0.45 * abs(float(np.dot(n, LIGHT)))
        cx0, cy0 = max(x0, 0), max(y0, 0)
        cx1, cy1 = min(x1, W), min(y1, H)
        w, h = cx1 - cx0, cy1 - cy0
        if w <= 0 or h <= 0:
            return None
        # Supersample (area integration like a real sensor pixel) to avoid
        # edge-position bias from minified bilinear texture sampling.
        ss = int(np.clip(2400 // max(w, h, 1), 1, 4))
        mips = tag_mips(tag_id)
        tex = mips[0]
        for m in mips:
            if m.shape[0] >= 1.2 * side * ss:
                tex = m
        s = tex.shape[0]
        src = np.array([[-0.5, -0.5], [s - 0.5, -0.5], [s - 0.5, s - 0.5], [-0.5, s - 0.5]], np.float32)
        dst = ((uv - [cx0, cy0] + 0.5) * ss - 0.5).astype(np.float32)
        Hm = cv2.getPerspectiveTransform(src, dst)
        texf = tex.astype(np.float32) * k
        warped = cv2.warpPerspective(texf, Hm, (w * ss, h * ss), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        alpha = cv2.warpPerspective(np.ones_like(texf), Hm, (w * ss, h * ss), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if ss > 1:
            warped = cv2.resize(warped * alpha, (w, h), interpolation=cv2.INTER_AREA)
            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
            warped = warped / np.maximum(alpha, 1e-4)
        if zb is not None:
            n_c = self.cam.R @ n
            dep = self._plane_depth(n_c, Pc[0], cx0, cy0, cx1, cy1)
            vis = dep < zb[cy0:cy1, cx0:cx1] + 0.004          # tag sits on the surface: small bias
            if not vis.any():
                return None
            alpha = alpha * vis
        roi = img[cy0:cy1, cx0:cx1]
        a3 = alpha[..., None]
        roi[:] = np.clip(roi * (1 - a3) + warped[..., None] * a3 + 0.5, 0, 255).astype(np.uint8)
        return uv

    # ------------------------------------------------------------------ scene
    def render_clean(self, t):
        """uint8 BGR image of the scene at time t (no sensor effects)."""
        img = self.background.copy()
        prims, (R, p), pose = self.act.scene(t)
        # soft shadow
        pel = pose.joints["pelvis"]
        ang = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        sh = np.stack([pel[0] + 0.35 * np.cos(ang), pel[1] + 0.25 * np.sin(ang), np.full(20, 0.002)], 1)
        overlay = img.copy()
        self._fill_world_poly(overlay, sh, (0, 0, 0), shade=False)
        cv2.addWeighted(overlay, 0.18, img, 0.82, 0, img)

        if getattr(self, "_zb", None) is None:
            self._zb = np.empty((self.cam.height, self.cam.width), np.float32)
        zb = self._zb
        zb.fill(np.inf)
        # roughly back-to-front (helps anti-aliased edges); the z-buffer resolves the rest
        items = []
        C = self.cam.C
        fwd = self.cam.R[2]
        for pr in prims:
            if pr[0] == "capsule":
                depth = float(np.dot((pr[1] + pr[2]) / 2 - C, fwd))
            elif pr[0] == "sphere":
                depth = float(np.dot(pr[1] - C, fwd))
            else:
                depth = float(np.dot(pr[1].mean(0) - C, fwd))
            items.append((depth, pr))
        items.sort(key=lambda x: -x[0])
        for _, pr in items:
            kind = pr[0]
            if kind == "capsule":
                self._shaded_capsule(img, zb, pr[1], pr[2], pr[3], pr[4], pr[5])
            elif kind == "sphere":
                self._shaded_capsule(img, zb, pr[1], pr[1], pr[2], pr[2], pr[3])
            elif kind == "poly":
                self._shaded_poly(img, zb, pr[1], pr[2])
        quads = []
        for m in self.mounts:
            plate = m.plate_body() @ R.T + p
            uv = self._draw_tag(img, plate, m.tag_id, zb=zb)
            if uv is not None:
                quads.append((m.tag_id, uv))
        self.last_tag_quads = quads
        return img

    def blur_samples(self, t, exposure):
        """Number of sub-frames needed so motion blur looks continuous."""
        if exposure <= 0:
            return 1
        pts = self.act.tracked_point([t - exposure / 2, t + exposure / 2])
        uv, z = self.cam.project(pts)
        if np.any(z < NEAR):
            return 4
        px = float(np.linalg.norm(uv[1] - uv[0]))
        return int(np.clip(math.ceil(px / 2.0), 1, 14))

    def render_exposure(self, t, env: EnvParams):
        """uint8 (no blur) or float32 (blurred) image."""
        n = self.blur_samples(t, env.exposure) if env.blur else 1
        if n == 1:
            return self.render_clean(t)
        acc = np.zeros((self.cam.height, self.cam.width, 3), np.float32)
        quads = []
        for k in range(n):
            tk = t + env.exposure * ((k + 0.5) / n - 0.5)
            cv2.accumulate(self.render_clean(tk), acc)
            quads += self.last_tag_quads
        self.last_tag_quads = quads
        acc *= 1.0 / n
        return acc

    def _noise_bank(self, sigma, rng):
        key = round(float(sigma), 3)
        if getattr(self, "_nb_key", None) != key:
            H, W = self.cam.height, self.cam.width
            bank = []
            for _ in range(6):
                f = np.empty((H, W), np.float32)
                cv2.setRNGSeed(int(rng.integers(0, 2**31 - 1)))
                cv2.randn(f, 0.0, float(sigma))
                g = np.round(f).astype(np.int16)
                bank.append(cv2.merge([g, g, g]))
            self._nb, self._nb_key = bank, key
        k = int(rng.integers(0, 12))
        nz = self._nb[k % 6]
        return cv2.flip(nz, (k // 6) - 1) if k >= 6 else nz

    def _gain_image(self, env):
        key = (round(env.brightness, 4), round(env.gradient, 4))
        if getattr(self, "_gi_key", None) != key:
            W, H = self.cam.width, self.cam.height
            g = env.brightness * (1 + env.gradient * np.linspace(-1, 1, W, dtype=np.float32))
            self._gi = np.ascontiguousarray(np.broadcast_to(g[None, :, None], (H, W, 3))).astype(np.float32)
            self._gi_key = key
        return self._gi

    def render(self, t, env: EnvParams, rng: np.random.Generator):
        """Final uint8 BGR frame including all sensor / environment effects.
        `t` is the start of the frame read-out (= mid-exposure of the top row)."""
        if env.rolling_shutter > 0:
            H = self.cam.height
            nb = 8
            img = np.empty((H, self.cam.width, 3), np.float32)
            quads = []
            for b in range(nb):
                r0, r1 = b * H // nb, (b + 1) * H // nb
                tb = t + env.rolling_shutter * (b + 0.5) / nb
                full = self.render_exposure(tb, env)
                img[r0:r1] = full[r0:r1]
                quads += self.last_tag_quads
            self.last_tag_quads = quads
        else:
            img = self.render_exposure(t, env)
        self._occlude(img, env, rng)
        if env.brightness != 1.0 or env.gradient != 0.0:
            img = cv2.multiply(img, self._gain_image(env), dtype=cv2.CV_32F)
        if img.dtype != np.uint8:
            img = cv2.convertScaleAbs(img)
        if env.noise_sigma > 0:
            img = cv2.add(img, self._noise_bank(env.noise_sigma, rng), dtype=cv2.CV_8U)
        return img

    def _occlude(self, img, env, rng):
        if env.occlusion_prob <= 0:
            return
        seen = set()
        for tid, uv in self.last_tag_quads:
            if tid in seen:
                continue
            seen.add(tid)
            if rng.random() >= env.occlusion_prob:
                continue
            c = uv.mean(0)
            size = float(np.linalg.norm(uv[0] - uv[2]))
            # random blob covering part of the tag (a finger, the other hand, a sleeve...)
            ang = rng.uniform(0, 2 * np.pi)
            cov = rng.uniform(0.25, 0.7)
            ctr = c + np.array([math.cos(ang), math.sin(ang)]) * size * (0.55 - cov * 0.5)
            k = rng.integers(5, 9)
            angs = np.sort(rng.uniform(0, 2 * np.pi, k))
            rad = size * rng.uniform(0.25, 0.45, k)
            poly = ctr + np.stack([np.cos(angs) * rad, np.sin(angs) * rad], 1)
            col = tuple(float(x) for x in rng.uniform(40, 200, 3))
            cv2.fillPoly(img, [self._fx(poly)], col, cv2.LINE_AA, SHIFT)
