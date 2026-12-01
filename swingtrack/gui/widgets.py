"""Shared Qt widgets: image view, matplotlib canvas, tag table, worker thread."""
from __future__ import annotations

import traceback

import cv2
import numpy as np
from PySide6.QtCore import QObject, QThread, Qt, Signal
from PySide6.QtGui import QImage, QPixmap, QFont
from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QFrame, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure


# --------------------------------------------------------------------------- images
def bgr_to_qimage(img):
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    if img.ndim == 2:
        return QImage(img.data, w, h, w, QImage.Format_Grayscale8).copy()
    return QImage(img.data, w, h, 3 * w, QImage.Format_BGR888).copy()


class ImageView(QLabel):
    """Shows a numpy BGR image scaled to fit, keeping aspect ratio."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background:#1e1e1e; color:#aaa; border-radius:6px;")
        self._pix = None

    def set_image(self, img):
        if img is None:
            self._pix = None
            self.clear()
            return
        self._pix = QPixmap.fromImage(bgr_to_qimage(img))
        self._rescale()

    def set_message(self, text):
        self._pix = None
        self.setText(text)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._rescale()

    def _rescale(self):
        if self._pix is not None:
            self.setPixmap(self._pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class MplCanvas(QWidget):
    def __init__(self, parent=None, figsize=(8, 6), toolbar=True):
        super().__init__(parent)
        self.fig = Figure(figsize=figsize, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        if toolbar:
            lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas)

    def draw(self):
        self.canvas.draw_idle()


def heading(text, size=13):
    l = QLabel(text)
    f = QFont()
    f.setPointSize(size)
    f.setBold(True)
    l.setFont(f)
    return l


def hline():
    f = QFrame()
    f.setFrameShape(QFrame.HLine)
    f.setFrameShadow(QFrame.Sunken)
    return f


# --------------------------------------------------------------------------- tags
class TagTable(QWidget):
    """Checkbox list of tag mounts with editable sizes (mm)."""
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Use", "ID", "Location", "Size mm"])
        self.table.verticalHeader().setVisible(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.setMinimumHeight(190)
        lay.addWidget(self.table)
        row = QHBoxLayout()
        for txt, fn in [("All", self._all), ("None", self._none), ("Defaults", self._defaults),
                        ("Keep 1 per group", self._one_per_group)]:
            b = QPushButton(txt)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)
        self._mounts = []
        self._floor_row = -1
        self._block = False

    def set_mounts(self, mounts, floor_mount=None, floor_on=True, floor_size=0.15):
        self._block = True
        self._mounts = list(mounts)
        rows = list(mounts) + ([floor_mount] if floor_mount is not None else [])
        self.table.setRowCount(len(rows))
        self._floor_row = len(mounts) if floor_mount is not None else -1
        for r, m in enumerate(rows):
            cb = QCheckBox()
            on = floor_on if r == self._floor_row else m.default_on
            cb.setChecked(on)
            cb.stateChanged.connect(self._emit)
            w = QWidget()
            l = QHBoxLayout(w)
            l.setContentsMargins(6, 0, 0, 0)
            l.addWidget(cb)
            self.table.setCellWidget(r, 0, w)
            it = QTableWidgetItem(str(m.tag_id))
            it.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(r, 1, it)
            it = QTableWidgetItem(m.name)
            it.setFlags(Qt.ItemIsEnabled)
            it.setToolTip(f"{m.group}: {m.name}")
            self.table.setItem(r, 2, it)
            sp = QDoubleSpinBox()
            sp.setRange(5, 400)
            sp.setDecimals(1)
            sp.setValue((floor_size if r == self._floor_row else m.size) * 1000)
            sp.valueChanged.connect(self._emit)
            self.table.setCellWidget(r, 3, sp)
        self._block = False
        self.changed.emit()

    def _cb(self, r):
        return self.table.cellWidget(r, 0).findChild(QCheckBox)

    def _emit(self, *_):
        if not self._block:
            self.changed.emit()

    def _set_all(self, fn):
        self._block = True
        for r in range(self.table.rowCount()):
            if r != self._floor_row:
                self._cb(r).setChecked(fn(r))
        self._block = False
        self.changed.emit()

    def _all(self):
        self._set_all(lambda r: True)

    def _none(self):
        self._set_all(lambda r: False)

    def _defaults(self):
        self._set_all(lambda r: self._mounts[r].default_on)

    def _one_per_group(self):
        seen = set()

        def f(r):
            g = self._mounts[r].group
            if g in seen:
                return False
            seen.add(g)
            return True
        self._set_all(f)

    def enabled(self):
        return {m.tag_id: self._cb(r).isChecked() for r, m in enumerate(self._mounts)}

    def sizes(self):
        return {m.tag_id: self.table.cellWidget(r, 3).value() / 1000 for r, m in enumerate(self._mounts)}

    def floor_on(self):
        return self._floor_row >= 0 and self._cb(self._floor_row).isChecked()

    def floor_size(self):
        return self.table.cellWidget(self._floor_row, 3).value() / 1000 if self._floor_row >= 0 else 0.15


# --------------------------------------------------------------------------- worker
class Worker(QThread):
    """Runs fn(progress=..., cancelled=...) in a background thread."""
    progress = Signal(int, int)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args, **kw):
        super().__init__()
        self.fn, self.args, self.kw = fn, args, kw
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            res = self.fn(*self.args, progress=lambda a, b: self.progress.emit(int(a), int(b)),
                          cancelled=lambda: self._cancel, **self.kw)
            self.finished_ok.emit(res)
        except Exception:
            self.failed.emit(traceback.format_exc())


def draw_overlay(img, record, scale=1.0, body_ids=None, trail=None, truth_trail=None, label=None):
    """Draw tag detections + tracked-point trails onto a frame (in place)."""
    if record is not None:
        for d in record.detections:
            c = (d.corners * scale).astype(np.float32)
            used = record.body is not None and d.tag_id in record.body.tag_ids
            col = (60, 220, 60) if used else ((0, 200, 255) if d.tag_id == 0 else (180, 180, 180))
            cv2.polylines(img, [np.round(c * 16).astype(np.int32)], True, col, 2, cv2.LINE_AA, 4)
            p = c.mean(0)
            cv2.putText(img, str(d.tag_id), (int(p[0]) + 6, int(p[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, col, 1, cv2.LINE_AA)
    for tr, col in ((truth_trail, (255, 120, 40)), (trail, (40, 40, 255))):
        if tr is not None and len(tr) > 1:
            pts = (np.asarray(tr) * scale)
            for a, b in zip(pts[:-1], pts[1:]):
                if np.all(np.isfinite(a)) and np.all(np.isfinite(b)):
                    cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), col, 2, cv2.LINE_AA)
            last = pts[-1]
            if np.all(np.isfinite(last)):
                cv2.circle(img, (int(last[0]), int(last[1])), 6, col, 2, cv2.LINE_AA)
    if label:
        cv2.putText(img, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return img
