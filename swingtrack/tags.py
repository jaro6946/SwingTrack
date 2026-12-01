"""AprilTag textures, tag mounts and rigid-body (tagged object) definitions.

A *tag mount* is one printed tag stuck on a rigid object.  The tag's local
frame: x to the right of the printed image, y toward the top of the image,
z out of the printed face (toward someone looking at it).

`size` is the edge length of the black square (what you measure on the
print).  The printed white quiet-zone border adds one cell on each side, so
the physical plate is 10/8 * size wide.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import frame_from_zx, make_T, normalize

FAMILY = "tag36h11"
CELLS_BLACK = 8          # 6 data cells + 1 black border each side
CELLS_TOTAL = 10         # + 1 white quiet-zone cell each side
PLATE_SCALE = CELLS_TOTAL / CELLS_BLACK

_DICT = None
_TEX_CACHE: dict[int, list[np.ndarray]] = {}


def _dict():
    global _DICT
    if _DICT is None:
        _DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    return _DICT


def tag_image(tag_id: int, px_per_cell: int = 16) -> np.ndarray:
    """Grayscale tag image including the white quiet zone."""
    m = cv2.aruco.generateImageMarker(_dict(), tag_id, CELLS_BLACK * px_per_cell)
    return cv2.copyMakeBorder(m, px_per_cell, px_per_cell, px_per_cell, px_per_cell,
                              cv2.BORDER_CONSTANT, value=255)


def tag_mips(tag_id: int) -> list[np.ndarray]:
    """Mip pyramid (largest first) used by the renderer to avoid aliasing."""
    if tag_id not in _TEX_CACHE:
        base = tag_image(tag_id, 32)            # 320 px
        mips = [base]
        while mips[-1].shape[0] > 20:
            mips.append(cv2.resize(mips[-1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        _TEX_CACHE[tag_id] = mips
    return _TEX_CACHE[tag_id]


# Corner order returned by the detector (pupil_apriltags), in tag-local coords
# (x right, y up):  c0=(+h,+h)  c1=(-h,+h)  c2=(-h,-h)  c3=(+h,-h)
# Tag families. The app's own layouts use tag36h11; other families (e.g. a
# printed tag25h9 already on a real paddle) get an ID offset so IDs never collide.
FAMILY_OFFSET = {"tag36h11": 0, "tag25h9": 1000, "tag16h5": 2000, "tagStandard41h12": 3000,
                 "tagCircle21h7": 4000, "tagStandard52h13": 5000}
FAMILIES = list(FAMILY_OFFSET)


def global_tag_id(family: str, tag_id: int) -> int:
    return FAMILY_OFFSET[family] + int(tag_id)


def family_of(global_id: int) -> str:
    fam = "tag36h11"
    for f, off in FAMILY_OFFSET.items():
        if global_id >= off >= FAMILY_OFFSET[fam]:
            fam = f
    return fam


def tag_label(global_id: int) -> str:
    f = family_of(global_id)
    return str(global_id) if f == "tag36h11" else f"{f}:{global_id - FAMILY_OFFSET[f]}"


DET_CORNER_SIGNS = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], float)


def tag_local_corners(size):
    h = size / 2
    c = np.zeros((4, 3))
    c[:, :2] = DET_CORNER_SIGNS * h
    return c


def plate_local_corners(size):
    """Plate (incl. white border) corners in texture order TL, TR, BR, BL."""
    a = size * PLATE_SCALE / 2
    return np.array([[-a, a, 0], [a, a, 0], [a, -a, 0], [-a, -a, 0]], float)


@dataclass
class TagMount:
    tag_id: int
    name: str
    pos: tuple                 # tag centre in body frame (m)
    normal: tuple              # tag face normal (body frame)
    up: tuple                  # direction of the top of the printed image (body frame)
    size: float = 0.04         # black-square edge (m)
    default_on: bool = True
    group: str = ""            # used to group checkboxes in the GUI

    def T_body_tag(self):
        n = normalize(self.normal)
        up = np.asarray(self.up, float)
        up = normalize(up - np.dot(up, n) * n)
        x = np.cross(up, n)
        R = np.column_stack([x, up, n])
        return make_T(R, np.asarray(self.pos, float))

    def corners_body(self, size=None):
        T = self.T_body_tag()
        c = tag_local_corners(self.size if size is None else size)
        return c @ T[:3, :3].T + T[:3, 3]

    def plate_body(self, size=None):
        T = self.T_body_tag()
        c = plate_local_corners(self.size if size is None else size)
        return c @ T[:3, :3].T + T[:3, 3]


@dataclass
class RigidBodyDef:
    """A tagged rigid object (golf club, bat, paddle, wrist band)."""
    name: str
    mounts: list[TagMount]
    tracked_point: tuple       # point of interest in body frame (club head, sweet spot...)
    tracked_name: str = "head"
    extra: dict = field(default_factory=dict)

    def mount_by_id(self, tid):
        for m in self.mounts:
            if m.tag_id == tid:
                return m
        return None


# The ground reference tag (lies flat on the floor, x axis = target direction)
FLOOR_TAG_ID = 0


def floor_mount(size=0.15):
    return TagMount(FLOOR_TAG_ID, "Ground reference (flat on floor)", (0, 0, 0),
                    (0, 0, 1), (0, 1, 0), size, True, "Ground")


def ring_of_tags(ids, z, radius, size, group, prefix, start_axis=(0.7071, 0.7071, 0)):
    """Four tags on the faces of a square sleeve around the body z axis
    (shaft / handle / barrel).  The top of each image points along +z.
    The sleeve is turned 45 deg to the face so that most cameras see two faces
    at once - two non-coplanar tags remove the single-tag pose ambiguity."""
    out = []
    ax = np.asarray(start_axis, float)
    names = ["front", "side A", "back", "side B"]
    for k, tid in enumerate(ids):
        ang = k * np.pi / 2
        n = np.array([np.cos(ang) * ax[0] - np.sin(ang) * ax[1],
                      np.sin(ang) * ax[0] + np.cos(ang) * ax[1], 0.0])
        out.append(TagMount(tid, f"{prefix} {names[k % 4]}", tuple(n * radius + np.array([0, 0, z])),
                            tuple(n), (0, 0, 1), size, True, group))
    return out
