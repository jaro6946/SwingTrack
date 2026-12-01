"""Real video page: one recorded camera view -> same tracking + analysis."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSlider, QSpinBox, QSplitter,
                               QVBoxLayout, QWidget)

from ..activities import ACTIVITIES, make_activity
from ..calibration import list_profiles
from ..geometry import inv_T
from ..realvideo import RealSettings, probe, process_video, read_frame
from ..tags import FAMILIES, floor_mount
from .widgets import ImageView, TagTable, Worker, draw_overlay, heading


def dspin(lo, hi, val, step=0.1, dec=2, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    if suffix:
        s.setSuffix(" " + suffix)
    return s


class RealVideoPage(QWidget):
    analysis_ready = Signal(object)
    show_analysis = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.path = None
        self.info = None
        self.result = None
        self.worker = None
        split = QSplitter(Qt.Horizontal)
        QHBoxLayout(self).addWidget(split)

        panel = QWidget()
        pl = QVBoxLayout(panel)
        pl.addWidget(heading("Real video"))
        row = QHBoxLayout()
        b = QPushButton("Load video…")
        b.clicked.connect(self._load)
        self.file_lbl = QLabel("No video loaded")
        self.file_lbl.setWordWrap(True)
        row.addWidget(b)
        row.addWidget(self.file_lbl, 1)
        pl.addLayout(row)

        g = QGroupBox("Capture")
        f = QFormLayout(g)
        self.activity = QComboBox()
        for k, cls in ACTIVITIES.items():
            self.activity.addItem(cls.label, k)
        self.activity.currentIndexChanged.connect(self._activity_changed)
        self.fps = dspin(0, 2000, 0, 30, 0, "fps")
        self.fps.setSpecialValueText("from file")
        self.fps.setToolTip("Phone slow-motion clips are often saved as 30 fps playback - enter the real capture "
                            "rate (e.g. 240) here.")
        self.t0 = dspin(0, 10000, 0, 0.1, 2, "s")
        self.t1 = dspin(0, 10000, 0, 0.1, 2, "s")
        self.t1.setSpecialValueText("end")
        f.addRow("Activity", self.activity)
        f.addRow("Capture frame rate", self.fps)
        f.addRow("Analyse from", self.t0)
        f.addRow("to", self.t1)
        pl.addWidget(g)

        g = QGroupBox("Camera lens")
        f = QFormLayout(g)
        self.profile = QComboBox()
        self.hfov = dspin(20, 140, 65, 1, 0, "deg")
        self.hfov.setToolTip("Only used for 'Estimate from FOV'. Typical phone main camera in video mode: 60-70°.")
        rb = QPushButton("↻")
        rb.setFixedWidth(30)
        rb.clicked.connect(self._reload_profiles)
        pr = QHBoxLayout()
        pr.addWidget(self.profile, 1)
        pr.addWidget(rb)
        f.addRow("Calibration", pr)
        f.addRow("FOV (fallback)", self.hfov)
        pl.addWidget(g)

        g = QGroupBox("World reference")
        f = QFormLayout(g)
        self.target = QComboBox()
        self.target.addItems(["Target is to the RIGHT of the image", "Target is to the LEFT of the image",
                              "Target is AWAY from the camera", "Target is TOWARD the camera"])
        self.toe = dspin(0, 1.0, 0.10, 0.01, 3, "m")
        f.addRow("If no floor tag", self.target)
        f.addRow("Toe line → floor tag centre", self.toe)
        note = QLabel("With a floor tag: lay it flat, printed x-axis (image right) pointing at the target, "
                      "image top toward the athlete. Without one the camera is assumed level and square to the "
                      "target line.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#666;")
        f.addRow(note)
        pl.addWidget(g)

        g = QGroupBox("Tags actually on the equipment")
        v = QVBoxLayout(g)
        self.tags = TagTable()
        v.addWidget(self.tags)
        pl.addWidget(g)

        # a single tag the user printed themselves (any family / ID / size)
        g = QGroupBox("Your own tag (instead of the table above)")
        f = QFormLayout(g)
        self.custom_on = QCheckBox("The equipment has one tag of its own")
        self.cfam = QComboBox()
        self.cfam.addItems(FAMILIES)
        self.cid = QSpinBox()
        self.cid.setRange(0, 2000)
        self.csize = dspin(5, 500, 150, 1, 1, "mm")
        self.csize.setToolTip("Edge length of the black square (not the white border).")
        self.cplace = QLabel("")
        self.cplace.setWordWrap(True)
        self.cplace.setStyleSheet("color:#666;")
        f.addRow(self.custom_on)
        f.addRow("Family", self.cfam)
        f.addRow("Tag ID", self.cid)
        f.addRow("Black-square size", self.csize)
        f.addRow(self.cplace)
        pl.addWidget(g)
        qs = QSettings("SwingTrack", "SwingTrack")
        self.custom_on.setChecked(qs.value("custom/on", False, type=bool))
        self.cfam.setCurrentText(qs.value("custom/family", "tag25h9"))
        self.cid.setValue(int(qs.value("custom/id", 0)))
        self.csize.setValue(float(qs.value("custom/size_mm", 150.0)))
        for w in (self.custom_on, self.cfam, self.cid, self.csize):
            sig = w.toggled if w is self.custom_on else (w.currentIndexChanged if w is self.cfam else w.valueChanged)
            sig.connect(self._custom_changed)
        g = QGroupBox("Processing")
        f = QFormLayout(g)
        self.smooth = dspin(5, 200, 30, 5, 0, "ms")
        f.addRow("Smoothing window", self.smooth)
        pl.addWidget(g)
        pl.addStretch(1)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(panel)
        sc.setMinimumWidth(420)
        split.addWidget(sc)

        right = QWidget()
        rl = QVBoxLayout(right)
        self.view = ImageView()
        self.view.set_message("Load a video recorded with one camera.")
        rl.addWidget(self.view, 1)
        ctr = QHBoxLayout()
        self.play = QPushButton("▶ Play")
        self.play.setCheckable(True)
        self.play.toggled.connect(lambda on: (self.play.setText("⏸ Pause" if on else "▶ Play"),
                                              self.timer.start() if on else self.timer.stop()))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self._show)
        self.tlabel = QLabel("")
        self.tlabel.setMinimumWidth(150)
        self.overlay = QCheckBox("Overlay")
        self.overlay.setChecked(True)
        self.overlay.toggled.connect(self._show)
        ctr.addWidget(self.play)
        ctr.addWidget(self.slider, 1)
        ctr.addWidget(self.tlabel)
        ctr.addWidget(self.overlay)
        rl.addLayout(ctr)
        row = QHBoxLayout()
        self.run_btn = QPushButton("Track && analyse")
        self.run_btn.setStyleSheet("font-weight:bold; padding:8px 18px;")
        self.run_btn.clicked.connect(self._run)
        self.run_btn.setEnabled(False)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(lambda: self.worker and self.worker.cancel())
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.ana_btn = QPushButton("View analysis ▶")
        self.ana_btn.setEnabled(False)
        self.ana_btn.clicked.connect(self.show_analysis.emit)
        row.addWidget(self.run_btn)
        row.addWidget(self.cancel_btn)
        row.addWidget(self.progress, 1)
        row.addWidget(self.ana_btn)
        rl.addLayout(row)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        rl.addWidget(self.status)
        split.addWidget(right)
        split.setSizes([440, 1100])
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        self._reload_profiles()
        self._activity_changed()

    def _reload_profiles(self):
        cur = self.profile.currentText()
        self.profile.clear()
        self.profile.addItem("Estimate from FOV", None)
        for p in list_profiles():
            self.profile.addItem(f"{p.name}  ({p.width}×{p.height}, {p.rms:.2f} px)", p)
        i = self.profile.findText(cur)
        if i >= 0:
            self.profile.setCurrentIndex(i)
        elif self.profile.count() > 1:
            self.profile.setCurrentIndex(1)

    def _activity_changed(self):
        act = make_activity(self.activity.currentData())
        self.tags.set_mounts(act.body_def.mounts, floor_mount(), True, 0.15)
        self.cplace.setText(f"Assumed position on the {act.label.split()[0].lower()} equipment: "
                            f"{act.body_def.mounts[0].name.lower()}. The floor tag (tag36h11 ID 0) can still be used.")
        self._custom_changed()

    def _custom_changed(self, *_):
        on = self.custom_on.isChecked()
        for w in (self.cfam, self.cid, self.csize):
            w.setEnabled(on)
        self.tags.table.setEnabled(not on)
        qs = QSettings("SwingTrack", "SwingTrack")
        qs.setValue("custom/on", on)
        qs.setValue("custom/family", self.cfam.currentText())
        qs.setValue("custom/id", self.cid.value())
        qs.setValue("custom/size_mm", self.csize.value())

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open video", "", "Video (*.mp4 *.mov *.avi *.mkv *.m4v);;All (*)")
        if not path:
            return
        try:
            self.info = probe(path)
        except Exception as e:
            QMessageBox.critical(self, "Video", str(e))
            return
        self.path = path
        self.result = None
        self.ana_btn.setEnabled(False)
        self.file_lbl.setText(f"{path}\n{self.info.width}×{self.info.height}, {self.info.fps:.2f} fps, "
                              f"{self.info.n_frames} frames ({self.info.duration:.1f} s)")
        self.slider.setRange(0, max(0, self.info.n_frames - 1))
        self.slider.setValue(0)
        self.run_btn.setEnabled(True)
        self._show()

    def settings(self):
        return RealSettings(activity=self.activity.currentData(), profile=self.profile.currentData(),
                            hfov=self.hfov.value(), capture_fps=self.fps.value(),
                            target_side=["right", "left", "away", "toward"][self.target.currentIndex()],
                            enabled_tags=self.tags.enabled(), tag_sizes=self.tags.sizes(),
                            floor_tag=self.tags.floor_on(), floor_size=self.tags.floor_size(),
                            toe_offset=self.toe.value(), t_start=self.t0.value(), t_end=self.t1.value(),
                            smooth_ms=self.smooth.value(),
                            custom_tag=((self.cfam.currentText(), self.cid.value(), self.csize.value() / 1000)
                                        if self.custom_on.isChecked() else None))

    def _run(self):
        if not self.path:
            return
        s = self.settings()
        if s.profile is not None and (s.profile.width / s.profile.height) != (self.info.width / self.info.height):
            QMessageBox.warning(self, "Calibration", "The calibration profile has a different aspect ratio than the "
                                "video - results will be wrong. Calibrate in the same video mode.")
        self.play.setChecked(False)
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress.setVisible(True)
        self.worker = Worker(process_video, self.path, s)
        self.worker.progress.connect(lambda a, b: (self.progress.setMaximum(b), self.progress.setValue(a)))
        self.worker.finished_ok.connect(self._done)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _failed(self, tb):
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress.setVisible(False)
        QMessageBox.critical(self, "Processing failed", tb)

    def _done(self, r):
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress.setVisible(False)
        if not r.frames:
            return
        self.result = r
        T_cw = inv_T(r.track.T_world_cam)
        P = r.track.points
        Pc = P @ T_cw[:3, :3].T + T_cw[:3, 3]
        uv = np.full((len(P), 2), np.nan)
        ok = np.isfinite(Pc[:, 0]) & (Pc[:, 2] > 0.05)
        if ok.any():
            pts, _ = cv2.projectPoints(Pc[ok], np.zeros(3), np.zeros(3), r.K, r.dist)
            uv[ok] = pts.reshape(-1, 2)
        self._uv = uv
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(r.frames) - 1)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._show()
        self.ana_btn.setEnabled(True)
        m = r.meas
        self.status.setText(f"Tracked equipment in {r.track.detection_rate * 100:.0f}% of {len(r.frames)} frames · "
                            f"reference: {r.track.frame_ref}" + ("" if m.ok else f" · ⚠ {m.message}")
                            + (f" · {m.message}" if m.ok and m.message else ""))
        self.analysis_ready.emit(r)

    def _show(self, *_):
        k = self.slider.value()
        if self.result is not None:
            r = self.result
            k = min(k, len(r.frames) - 1)
            img = cv2.imdecode(r.frames[k], cv2.IMREAD_COLOR)
            if self.overlay.isChecked():
                a = max(0, k - 60)
                draw_overlay(img, r.track.records[k], scale=r.frame_scale, trail=self._uv[a:k + 1],
                             label=f"frame {k + 1}/{len(r.frames)}")
            self.view.set_image(img)
            self.tlabel.setText(f"t = {r.track.times[k]:.3f} s")
        elif self.path:
            f = read_frame(self.path, k)
            if f is not None:
                self.view.set_image(f)
                self.tlabel.setText(f"t = {k / self.info.fps:.3f} s (file)")

    def _tick(self):
        n = len(self.result.frames) if self.result else (self.info.n_frames if self.info else 0)
        if n:
            v = self.slider.value() + 1
            self.slider.setValue(0 if v >= n else v)
