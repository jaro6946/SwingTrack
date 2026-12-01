"""Draws the SwingTrack pickleball-paddle icon and writes assets/swingtrack.ico (multi-size, PNG-encoded)."""
import struct
from pathlib import Path

import cv2
import numpy as np

S = 1024  # draw big, then downsample for clean edges


def draw():
    img = np.zeros((S, S, 4), np.uint8)
    c = lambda bgr: (*bgr, 255)
    # paddle is drawn upright then rotated 35 deg
    canvas = np.zeros_like(img)
    cx, top = S // 2, 70
    face_w, face_h = 560, 600
    # handle
    hw, hy0, hy1 = 120, top + face_h - 40, S - 60
    cv2.rectangle(canvas, (cx - hw // 2, hy0), (cx + hw // 2, hy1), c((40, 40, 40)), -1, cv2.LINE_AA)
    for y in range(hy0 + 60, hy1 - 20, 45):  # grip wrap
        cv2.line(canvas, (cx - hw // 2, y), (cx + hw // 2, y + 25), c((90, 90, 90)), 10, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, hy1), (hw // 2 + 10, 22), 0, 0, 360, c((25, 25, 25)), -1, cv2.LINE_AA)
    # face: rounded rectangle (edge guard + face colour)
    def rrect(x0, y0, x1, y1, r, col):
        cv2.rectangle(canvas, (x0 + r, y0), (x1 - r, y1), col, -1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x0, y0 + r), (x1, y1 - r), col, -1, cv2.LINE_AA)
        for px, py in [(x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)]:
            cv2.circle(canvas, (px, py), r, col, -1, cv2.LINE_AA)
    x0, x1, y0, y1 = cx - face_w // 2, cx + face_w // 2, top, top + face_h
    rrect(x0, y0, x1, y1, 200, c((30, 30, 30)))                       # edge guard
    rrect(x0 + 28, y0 + 28, x1 - 28, y1 - 28, 175, c((60, 150, 30)))  # green face (BGR)
    # small AprilTag-style square on the face (nod to the tracking)
    t, tx, ty = 220, cx - 110, y0 + 190
    cv2.rectangle(canvas, (tx - 25, ty - 25), (tx + t + 25, ty + t + 25), c((255, 255, 255)), -1)
    cv2.rectangle(canvas, (tx, ty), (tx + t, ty + t), c((0, 0, 0)), -1)
    cell = t / 6
    pat = ["101101", "010010", "110011", "001100", "101010", "011101"]
    for r in range(1, 5):
        for q in range(1, 5):
            if pat[r][q] == "1":
                cv2.rectangle(canvas, (int(tx + q * cell), int(ty + r * cell)),
                              (int(tx + (q + 1) * cell) - 1, int(ty + (r + 1) * cell) - 1), c((255, 255, 255)), -1)
    M = cv2.getRotationMatrix2D((S / 2, S / 2), -35, 0.92)
    img = cv2.warpAffine(canvas, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    # ball
    cv2.circle(img, (210, 800), 105, c((40, 220, 245)), -1, cv2.LINE_AA)
    for dx, dy in [(-40, -30), (30, -45), (45, 25), (-20, 40), (-50, 20), (10, 0)]:
        cv2.circle(img, (210 + dx, 800 + dy), 13, c((20, 160, 190)), -1, cv2.LINE_AA)
    return img


def write_ico(img, path, sizes=(256, 128, 64, 48, 32, 24, 16)):
    pngs = []
    for s in sizes:
        im = cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)
        pngs.append(cv2.imencode(".png", im)[1].tobytes())
    header = struct.pack("<HHH", 0, 1, len(sizes))
    off = 6 + 16 * len(sizes)
    entries, data = b"", b""
    for s, p in zip(sizes, pngs):
        entries += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(p), off + len(data))
        data += p
    Path(path).write_bytes(header + entries + data)


if __name__ == "__main__":
    here = Path(__file__).parent
    im = draw()
    cv2.imwrite(str(here / "swingtrack_icon.png"), cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA))
    write_ico(im, here / "swingtrack.ico")
    print("ok")
