"""Camera calibration page (checkerboard video -> lens profile)."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QProgressBar, QPushButton, QScrollArea, QSpinBox, QSplitter, QVBoxLayout,
                               QWidget)

from ..calibration import (PROFILE_DIR, CameraProfile, calibrate_video, checkerboard_image, list_profiles,
                           save_checkerboard_pdf, save_profile)
from ..realvideo import read_frame
from .widgets import ImageView, Worker, heading

HELP = """<b>How to calibrate (one time per phone + video mode)</b><ol>
<li>Print the checkerboard at <b>100 % / actual size</b>. Measure one square with a ruler and enter that value.</li>
<li>Tape it to something flat and stiff (clipboard, foam board).</li>
<li>Use the <b>same phone, lens (1×), resolution and frame rate</b> you will film swings with. Lock focus/exposure if
you can and turn video stabilisation off.</li>
<li>Record 20–30 s while slowly moving and tilting the board: all four corners and edges of the frame, near and far,
tilted ±30–45° in different directions. Avoid motion blur.</li>
<li>Load the clip here and press <i>Calibrate</i>. A reprojection error below ~0.5 px is good; above 1 px, redo it.</li>
</ol>"""


class CalibrationPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.video = None
        self.res = None
        self.worker = None
        split = QSplitter(Qt.Horizontal)
        QHBoxLayout(self).addWidget(split)
        panel = QWidget()
        pl = QVBoxLayout(panel)
        pl.addWidget(heading("Camera calibration"))
        h = QLabel(HELP)
        h.setWordWrap(True)
        pl.addWidget(h)

        g = QGroupBox("1. Checkerboard")
        f = QFormLayout(g)
        self.cols = QSpinBox()
        self.cols.setRange(4, 20)
        self.cols.setValue(10)
        self.rows = QSpinBox()
        self.rows.setRange(3, 20)
        self.rows.setValue(7)
        self.sq = QDoubleSpinBox()
        self.sq.setRange(5, 200)
        self.sq.setValue(25.0)
        self.sq.setSuffix(" mm")
        f.addRow("Squares across", self.cols)
        f.addRow("Squares down", self.rows)
        f.addRow("Square size (measured)", self.sq)
        r = QHBoxLayout()
        b1 = QPushButton("Save printable PDF…")
        b1.clicked.connect(self._save_pdf)
        b2 = QPushButton("Save PNG…")
        b2.clicked.connect(self._save_png)
        r.addWidget(b1)
        r.addWidget(b2)
        f.addRow(r)
        pl.addWidget(g)

        g = QGroupBox("2. Calibration video")
        v = QVBoxLayout(g)
        r = QHBoxLayout()
        b = QPushButton("Load video…")
        b.clicked.connect(self._load)
        self.vlbl = QLabel("—")
        self.vlbl.setWordWrap(True)
        r.addWidget(b)
        r.addWidget(self.vlbl, 1)
        v.addLayout(r)
        r = QHBoxLayout()
        self.cal_btn = QPushButton("Calibrate")
        self.cal_btn.setEnabled(False)
        self.cal_btn.setStyleSheet("font-weight:bold; padding:6px 16px;")
        self.cal_btn.clicked.connect(self._calibrate)
        self.progress = QProgressBar()
        r.addWidget(self.cal_btn)
        r.addWidget(self.progress, 1)
        v.addLayout(r)
        pl.addWidget(g)

        g = QGroupBox("3. Result")
        f = QFormLayout(g)
        self.out = QLabel("—")
        self.out.setWordWrap(True)
        self.out.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.name = QLineEdit("My phone 1080p240")
        self.save_btn = QPushButton("Save camera profile")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self._save_profile)
        f.addRow(self.out)
        f.addRow("Profile name", self.name)
        f.addRow(self.save_btn)
        pl.addWidget(g)
        self.existing = QLabel("")
        self.existing.setWordWrap(True)
        pl.addWidget(self.existing)
        pl.addStretch(1)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(panel)
        sc.setMinimumWidth(420)
        split.addWidget(sc)

        right = QWidget()
        rl = QVBoxLayout(right)
        self.view = ImageView()
        self.view.set_message("Checkerboard preview / calibration result")
        rl.addWidget(self.view, 1)
        self.vcap = QLabel("")
        rl.addWidget(self.vcap)
        split.addWidget(right)
        split.setSizes([460, 1000])
        self._refresh_existing()
        self._preview_board()
        for w in (self.cols, self.rows, self.sq):
            w.valueChanged.connect(self._preview_board)

    def _refresh_existing(self):
        ps = list_profiles()
        self.existing.setText(f"<b>Saved profiles</b> ({PROFILE_DIR}):<br>" +
                              ("<br>".join(f"• {p.name} — {p.width}×{p.height}, f={p.K[0, 0]:.0f}px, rms {p.rms:.2f}px"
                                           for p in ps) or "none yet"))

    def _preview_board(self):
        if self.res is None:
            img = checkerboard_image(self.cols.value(), self.rows.value(), self.sq.value(), dpi=60)
            self.view.set_image(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
            self.vcap.setText(f"Inner corners: {self.cols.value() - 1} × {self.rows.value() - 1}")

    def _save_pdf(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save checkerboard PDF", "checkerboard.pdf", "PDF (*.pdf)")
        if p:
            try:
                save_checkerboard_pdf(p, self.cols.value(), self.rows.value(), self.sq.value())
            except Exception as e:
                QMessageBox.warning(self, "Checkerboard", str(e))

    def _save_png(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save checkerboard PNG", "checkerboard.png", "PNG (*.png)")
        if p:
            cv2.imwrite(p, checkerboard_image(self.cols.value(), self.rows.value(), self.sq.value(), dpi=300))

    def _load(self):
        p, _ = QFileDialog.getOpenFileName(self, "Calibration video", "", "Video (*.mp4 *.mov *.avi *.mkv *.m4v);;All (*)")
        if not p:
            return
        self.video = p
        cap = cv2.VideoCapture(p)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        self.vlbl.setText(f"{p}\n{w}×{h}, {fps:.1f} fps, {n} frames")
        self.cal_btn.setEnabled(True)
        f = read_frame(p, n // 2)
        if f is not None:
            self.view.set_image(f)

    def _calibrate(self):
        self.cal_btn.setEnabled(False)
        self.worker = Worker(calibrate_video, self.video, self.cols.value(), self.rows.value(), self.sq.value())
        self.worker.progress.connect(lambda a, b: (self.progress.setMaximum(b), self.progress.setValue(a)))
        self.worker.finished_ok.connect(self._done)
        self.worker.failed.connect(lambda tb: (self.cal_btn.setEnabled(True), QMessageBox.critical(self, "Calibration", tb.strip().splitlines()[-1])))
        self.worker.start()

    def _done(self, res):
        self.cal_btn.setEnabled(True)
        self.res = res
        K, d = res["K"], res["dist"]
        W, H = res["size"]
        hfov = 2 * np.degrees(np.arctan(W / 2 / K[0, 0]))
        quality = "good" if res["rms"] < 0.5 else ("acceptable" if res["rms"] < 1.0 else "poor - redo")
        self.out.setText(f"Reprojection error: <b>{res['rms']:.3f} px</b> ({quality})<br>"
                         f"Frames with board: {res['n_found']}, used: {res['n_used']}<br>"
                         f"fx, fy = {K[0, 0]:.1f}, {K[1, 1]:.1f} px · cx, cy = {K[0, 2]:.1f}, {K[1, 2]:.1f}<br>"
                         f"Horizontal FOV ≈ {hfov:.1f}°<br>Distortion k1,k2,p1,p2,k3 = "
                         + ", ".join(f"{x:.4f}" for x in d[:5]))
        self.save_btn.setEnabled(True)
        f = read_frame(self.video, res["frames"][0])
        if f is not None:
            und = cv2.undistort(f, K, d)
            self.view.set_image(np.hstack([f, und]))
            self.vcap.setText("Left: original frame · Right: undistorted (straight edges should look straight)")

    def _save_profile(self):
        r = self.res
        W, H = r["size"]
        p = CameraProfile(self.name.text().strip() or "camera", W, H, r["K"], r["dist"], r["rms"], r["n_used"])
        path = save_profile(p)
        self._refresh_existing()
        QMessageBox.information(self, "Saved", f"Saved to {path}\nSelect it on the Real Video page.")
