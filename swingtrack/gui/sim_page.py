"""Simulation page: scenario / camera / tags / randomness, preview and playback."""
from __future__ import annotations

import copy

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QMessageBox, QProgressBar, QPushButton, QScrollArea, QSlider, QSpinBox, QSplitter,
                               QVBoxLayout, QWidget)

from ..activities import ACTIVITIES, CAMERA_NAMES, make_activity
from ..simulation import RandomSettings, SimSettings, preview_frame, run_sim
from ..tags import floor_mount
from .widgets import ImageView, TagTable, Worker, draw_overlay, heading

RESOLUTIONS = [("1280 x 720", 1280, 720), ("1920 x 1080", 1920, 1080), ("2560 x 1440", 2560, 1440),
               ("3840 x 2160", 3840, 2160)]


def dspin(lo, hi, val, step=0.1, dec=2, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    if suffix:
        s.setSuffix(" " + suffix)
    return s


def ispin(lo, hi, val, suffix=""):
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(val)
    if suffix:
        s.setSuffix(" " + suffix)
    return s


class SimPage(QWidget):
    analysis_ready = Signal(object)     # new result (analysis page updates itself)
    show_analysis = Signal()
    open_monte_carlo = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.result = None
        self.worker = None
        self._cache = {}
        self._frame_cache = {}
        self._building = True

        split = QSplitter(Qt.Horizontal)
        outer = QHBoxLayout(self)
        outer.addWidget(split)

        # ---------------- left: controls
        panel = QWidget()
        pl = QVBoxLayout(panel)
        pl.addWidget(heading("Simulation setup"))

        g = QGroupBox("Scenario")
        f = QFormLayout(g)
        self.activity = QComboBox()
        for k, cls in ACTIVITIES.items():
            self.activity.addItem(cls.label, k)
        self.height_m = dspin(1.4, 2.1, 1.78, 0.01, 2, "m")
        f.addRow("Simulation", self.activity)
        f.addRow("Athlete height", self.height_m)
        pl.addWidget(g)

        g = QGroupBox("Camera")
        f = QFormLayout(g)
        self.camera = QComboBox()
        self.camera.addItems(CAMERA_NAMES + ["Free orbit"])
        self.az = dspin(-180, 180, 30, 5, 0, "deg")
        self.el = dspin(-10, 89, 10, 5, 0, "deg")
        self.dist = dspin(1.0, 15, 4.5, 0.1, 1, "m")
        orb = QHBoxLayout()
        for w, t in ((self.az, "az"), (self.el, "el"), (self.dist, "dist")):
            orb.addWidget(QLabel(t))
            orb.addWidget(w)
        self.orbit_row = QWidget()
        self.orbit_row.setLayout(orb)
        self.res = QComboBox()
        for name, w, h in RESOLUTIONS:
            self.res.addItem(name, (w, h))
        self.res.setCurrentIndex(1)
        self.hfov = dspin(20, 120, 60, 1, 0, "deg")
        self.fps = dspin(15, 1000, 240, 30, 0, "fps")
        self.shutter = dspin(30, 20000, 4000, 250, 0)
        self.shutter.setPrefix("1/")
        self.shutter.setSuffix(" s")
        self.rs = dspin(0, 40, 0, 1, 1, "ms")
        self.rs.setToolTip("Rolling-shutter read-out time (phones are typically 5-20 ms). 0 = global shutter.")
        self.blur = QCheckBox("Motion blur")
        self.blur.setChecked(True)
        f.addRow("View", self.camera)
        f.addRow("Free orbit", self.orbit_row)
        f.addRow("Resolution", self.res)
        f.addRow("Horizontal FOV", self.hfov)
        f.addRow("Frame rate", self.fps)
        f.addRow("Shutter speed", self.shutter)
        f.addRow("Rolling shutter", self.rs)
        f.addRow("", self.blur)
        pl.addWidget(g)

        g = QGroupBox("AprilTags on the equipment (ideal layout - untick to mimic your real setup)")
        v = QVBoxLayout(g)
        self.tags = TagTable()
        v.addWidget(self.tags)
        pl.addWidget(g)

        g = QGroupBox("Randomness")
        v = QVBoxLayout(g)
        self.rand_on = QCheckBox("Inject randomness")
        v.addWidget(self.rand_on)
        R = RandomSettings()
        self.r_motion = QCheckBox("Swing / motion variation")
        self.r_motion.setChecked(True)
        fm = QFormLayout()
        self.r_speed = dspin(0, 30, R.speed_pct, 1, 1, "% speed (1σ)")
        self.r_plane = dspin(0, 15, R.plane_deg, 0.5, 1, "° plane (1σ)")
        self.r_path = dspin(0, 15, R.path_deg, 0.5, 1, "° path (1σ)")
        self.r_impact = dspin(0, 15, R.impact_deg, 0.5, 1, "° impact point (1σ)")
        self.r_tempo = dspin(0, 40, R.tempo_pct, 1, 0, "% tempo (1σ)")
        self.r_height = dspin(0, 20, R.height_cm, 1, 0, "cm height (1σ)")
        self.r_reach = dspin(0, 20, R.reach_deg, 1, 0, "° flexibility (1σ)")
        for w in (self.r_speed, self.r_plane, self.r_path, self.r_impact, self.r_tempo, self.r_height, self.r_reach):
            fm.addRow("", w)
        v.addWidget(self.r_motion)
        v.addLayout(fm)
        self.r_sensor = QCheckBox("Camera / sensor")
        self.r_sensor.setChecked(True)
        fs = QFormLayout()
        self.r_noise = dspin(0, 30, R.noise_sigma, 0.5, 1, "gray lvls extra noise")
        self.r_campos = dspin(0, 20, R.cam_pos_cm, 0.5, 1, "cm camera position err")
        self.r_camrot = dspin(0, 5, R.cam_rot_deg, 0.1, 2, "° camera angle err")
        self.r_focal = dspin(0, 10, R.focal_pct, 0.1, 1, "% focal length err")
        for w in (self.r_noise, self.r_campos, self.r_camrot, self.r_focal):
            fs.addRow("", w)
        v.addWidget(self.r_sensor)
        v.addLayout(fs)
        self.r_env = QCheckBox("Environment")
        self.r_env.setChecked(True)
        fe = QFormLayout()
        self.r_bright = dspin(0, 60, R.brightness_pct, 5, 0, "% brightness (1σ)")
        self.r_grad = dspin(0, 60, R.gradient_pct, 5, 0, "% lighting gradient")
        self.r_occl = dspin(0, 50, R.occlusion_pct, 1, 0, "% tag occlusion / frame")
        for w in (self.r_bright, self.r_grad, self.r_occl):
            fe.addRow("", w)
        v.addWidget(self.r_env)
        v.addLayout(fe)
        sr = QHBoxLayout()
        self.seed = ispin(0, 10_000_000, 1)
        b = QPushButton("New seed")
        b.clicked.connect(lambda: self.seed.setValue(int(np.random.randint(0, 10_000_000))))
        sr.addWidget(QLabel("Seed"))
        sr.addWidget(self.seed)
        sr.addWidget(b)
        v.addLayout(sr)
        pl.addWidget(g)

        g = QGroupBox("Processing")
        f = QFormLayout(g)
        self.smooth = dspin(5, 200, 30, 5, 0, "ms")
        self.smooth.setToolTip("Savitzky-Golay smoothing window applied to the tracked path before differentiating.")
        self.window_only = QCheckBox("Only render the analysed part of the swing (faster)")
        f.addRow("Smoothing window", self.smooth)
        f.addRow("", self.window_only)
        pl.addWidget(g)
        pl.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setMinimumWidth(430)
        split.addWidget(scroll)

        # ---------------- right: view
        right = QWidget()
        rl = QVBoxLayout(right)
        self.view = ImageView()
        rl.addWidget(self.view, 1)
        ctr = QHBoxLayout()
        self.play = QPushButton("▶ Play")
        self.play.setCheckable(True)
        self.play.toggled.connect(self._toggle_play)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.valueChanged.connect(self._slider_moved)
        self.tlabel = QLabel("t = 0.000 s")
        self.tlabel.setMinimumWidth(170)
        self.speed = QComboBox()
        self.speed.addItems(["1/20x", "1/8x", "1/4x", "1/2x", "1x"])
        self.speed.setCurrentIndex(1)
        self.overlay = QCheckBox("Overlay")
        self.overlay.setChecked(True)
        self.overlay.toggled.connect(lambda: self._show_current())
        ctr.addWidget(self.play)
        ctr.addWidget(self.slider, 1)
        ctr.addWidget(self.tlabel)
        ctr.addWidget(self.speed)
        ctr.addWidget(self.overlay)
        rl.addLayout(ctr)
        brow = QHBoxLayout()
        self.run_btn = QPushButton("Run simulation")
        self.run_btn.setStyleSheet("font-weight:bold; padding:8px 18px;")
        self.run_btn.clicked.connect(self._run)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel)
        self.ana_btn = QPushButton("View analysis ▶")
        self.ana_btn.setEnabled(False)
        self.ana_btn.clicked.connect(self.show_analysis.emit)
        self.mc_btn = QPushButton("Monte Carlo… ▶")
        self.mc_btn.clicked.connect(self.open_monte_carlo.emit)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        brow.addWidget(self.run_btn)
        brow.addWidget(self.cancel_btn)
        brow.addWidget(self.progress, 1)
        brow.addWidget(self.ana_btn)
        brow.addWidget(self.mc_btn)
        rl.addLayout(brow)
        self.status = QLabel("Preview mode - drag the slider to scrub through the motion. "
                             "Legend: green = tag used for pose, grey = seen but not used, orange = floor tag; "
                             "red trail = measured, blue trail = truth.")
        self.status.setWordWrap(True)
        rl.addWidget(self.status)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([460, 1100])

        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(40)
        self._preview_timer.timeout.connect(self._show_current)

        # wiring
        self.activity.currentIndexChanged.connect(self._activity_changed)
        for w in (self.height_m, self.az, self.el, self.dist, self.hfov):
            w.valueChanged.connect(self._settings_changed)
        self.camera.currentIndexChanged.connect(self._settings_changed)
        self.res.currentIndexChanged.connect(self._settings_changed)
        self.tags.changed.connect(self._settings_changed)
        self.rand_on.toggled.connect(self._update_enabled)
        for cb in (self.r_motion, self.r_sensor, self.r_env):
            cb.toggled.connect(self._update_enabled)
        self._building = False
        self._activity_changed()
        self._update_enabled()

    # ------------------------------------------------------------------ settings
    def _update_enabled(self):
        on = self.rand_on.isChecked()
        for cb, ws in ((self.r_motion, (self.r_speed, self.r_plane, self.r_path, self.r_impact, self.r_tempo,
                                        self.r_height, self.r_reach)),
                       (self.r_sensor, (self.r_noise, self.r_campos, self.r_camrot, self.r_focal)),
                       (self.r_env, (self.r_bright, self.r_grad, self.r_occl))):
            cb.setEnabled(on)
            for w in ws:
                w.setEnabled(on and cb.isChecked())
        self.orbit_row.setEnabled(self.camera.currentText() == "Free orbit")

    def _activity_changed(self):
        key = self.activity.currentData()
        act = make_activity(key)
        self.tags.set_mounts(act.body_def.mounts, floor_mount(), True, 0.15)
        self.fps.setValue(act.default_fps)
        self.shutter.setValue(act.default_shutter)
        for i in range(self.res.count()):
            if self.res.itemData(i) == act.default_res:
                self.res.setCurrentIndex(i)
        self.dist.setValue(act.cam_dist)
        self.window_only.setChecked(act.is_swing)
        self.window_only.setEnabled(act.is_swing)
        self._settings_changed()

    def current_settings(self) -> SimSettings:
        w, h = self.res.currentData()
        r = RandomSettings(
            enabled=self.rand_on.isChecked(),
            motion=self.r_motion.isChecked(), speed_pct=self.r_speed.value(), plane_deg=self.r_plane.value(),
            path_deg=self.r_path.value(), impact_deg=self.r_impact.value(), tempo_pct=self.r_tempo.value(),
            height_cm=self.r_height.value(), reach_deg=self.r_reach.value(),
            sensor=self.r_sensor.isChecked(), noise_sigma=self.r_noise.value(), cam_pos_cm=self.r_campos.value(),
            cam_rot_deg=self.r_camrot.value(), focal_pct=self.r_focal.value(),
            env=self.r_env.isChecked(), brightness_pct=self.r_bright.value(), gradient_pct=self.r_grad.value(),
            occlusion_pct=self.r_occl.value())
        return SimSettings(
            activity=self.activity.currentData(), athlete_height=self.height_m.value(),
            camera=self.camera.currentText(), orbit=(self.az.value(), self.el.value(), self.dist.value()),
            width=w, height=h, hfov=self.hfov.value(), fps=self.fps.value(), shutter=self.shutter.value(),
            rolling_shutter_ms=self.rs.value(), motion_blur=self.blur.isChecked(),
            enabled_tags=self.tags.enabled(), tag_sizes=self.tags.sizes(), floor_tag=self.tags.floor_on(),
            floor_size=self.tags.floor_size(), smooth_ms=self.smooth.value(), window_only=self.window_only.isChecked(),
            random=r, seed=self.seed.value())

    def _settings_changed(self, *_):
        if self._building:
            return
        self._update_enabled()
        if self.result is not None:
            self.result = None
            self._frame_cache.clear()
            self.slider.blockSignals(True)
            self.slider.setRange(0, 1000)
            self.slider.blockSignals(False)
            self.status.setText("Settings changed - preview mode. Press Run simulation to capture and analyse.")
        self._preview_timer.start()

    # ------------------------------------------------------------------ view
    def _slider_moved(self, *_):
        self._preview_timer.start() if self.result is None else self._show_current()

    def _show_current(self):
        if self.result is None:
            s = self.current_settings()
            act = make_activity(s.activity)
            t = self.slider.value() / 1000 * act.duration
            try:
                img, act = preview_frame(s, t, self._cache)
            except Exception as e:
                self.view.set_message(f"Preview failed: {e}")
                return
            if self.overlay.isChecked():
                draw_overlay(img, None, label=f"{s.camera}  (preview)")
            self.view.set_image(img)
            self.tlabel.setText(f"t = {t:.3f} s")
            return
        r = self.result
        k = min(self.slider.value(), len(r.frames) - 1)
        img = cv2.imdecode(r.frames[k], cv2.IMREAD_COLOR)
        if self.overlay.isChecked():
            a = max(0, k - 60)
            draw_overlay(img, r.track.records[k], trail=self._meas_uv[a:k + 1], truth_trail=self._truth_uv[a:k + 1],
                         label=f"{r.camera_name}   frame {k + 1}/{len(r.frames)}")
        self.view.set_image(img)
        self.tlabel.setText(f"t = {r.track.times[k]:.3f} s")

    def _toggle_play(self, on):
        self.play.setText("⏸ Pause" if on else "▶ Play")
        self.timer.start() if on else self.timer.stop()

    def _tick(self):
        sp = [1 / 20, 1 / 8, 1 / 4, 1 / 2, 1][self.speed.currentIndex()]
        if self.result is None:
            act = make_activity(self.activity.currentData())
            step = max(1, int(round(0.033 * sp / act.duration * 1000)))
            v = self.slider.value() + step
            self.slider.setValue(0 if v > 1000 else v)
        else:
            step = max(1, int(round(0.033 * sp * self.result.settings.fps)))
            v = self.slider.value() + step
            self.slider.setValue(0 if v >= len(self.result.frames) else v)

    # ------------------------------------------------------------------ run
    def _run(self):
        s = self.current_settings()
        self.play.setChecked(False)
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.status.setText("Rendering frames, detecting tags and estimating poses…")
        self.worker = Worker(run_sim, s, keep_frames=True)
        self.worker.progress.connect(lambda a, b: (self.progress.setMaximum(b), self.progress.setValue(a)))
        self.worker.finished_ok.connect(self._done)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _cancel(self):
        if self.worker:
            self.worker.cancel()

    def _failed(self, tb):
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress.setVisible(False)
        QMessageBox.critical(self, "Simulation failed", tb)

    def _done(self, r):
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress.setVisible(False)
        if not r.frames:
            self.status.setText("Cancelled.")
            return
        self.result = r
        T_cw = r.cam_nominal.T_cam_world
        pts = r.track.points
        uv, z = r.cam_nominal.project(pts)
        uv[~np.isfinite(pts[:, 0])] = np.nan
        self._meas_uv = uv
        tuv, _ = r.cam_true.project(r.truth_at_frames)
        self._truth_uv = tuv
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(r.frames) - 1)
        imp = r.meas.events.get("impact") or r.truth.events.get("impact") or r.truth.events.get("bottom")
        k0 = int(np.argmin(np.abs(r.track.times - imp))) if imp is not None else 0
        self.slider.setValue(k0)
        self.slider.blockSignals(False)
        self.ana_btn.setEnabled(True)
        self._show_current()
        m = r.meas
        if r.kind == "swing":
            txt = (f"Done: {len(r.frames)} frames, tracked in {r.detection_rate * 100:.0f}% · "
                   f"peak speed {m.get('peak_speed') or float('nan'):.1f} m/s (truth {r.truth.get('peak_speed'):.1f}) · "
                   f"3D position RMS error {r.pos_rms_cm:.1f} cm · reference: {r.track.frame_ref}")
        else:
            txt = (f"Done: {len(r.frames)} frames, tracked in {r.detection_rate * 100:.0f}% · "
                   f"lowest fingertip {m.get('min_height') or float('nan'):.1f} cm (truth {r.truth.get('min_height'):.1f}) · "
                   f"position RMS error {r.pos_rms_cm:.1f} cm · reference: {r.track.frame_ref}")
        if not m.ok:
            txt += "  ⚠ " + m.message
        self.status.setText(txt)
        self.analysis_ready.emit(r)
