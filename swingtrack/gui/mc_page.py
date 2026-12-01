"""Monte Carlo page: run N randomised trials across several cameras and compare."""
from __future__ import annotations

import os
import time

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QMessageBox, QProgressBar, QPushButton, QScrollArea, QSpinBox, QSplitter, QTableWidget,
                               QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from ..activities import ACTIVITIES, CAMERA_NAMES
from ..montecarlo import METRICS, run_monte_carlo
from .widgets import MplCanvas, Worker, heading

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]


def _it(text, left=False, bold=False, bg=None):
    it = QTableWidgetItem(text)
    it.setTextAlignment((Qt.AlignLeft if left else Qt.AlignRight) | Qt.AlignVCenter)
    it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
    if bold:
        f = it.font()
        f.setBold(True)
        it.setFont(f)
    if bg:
        it.setBackground(QColor(bg))
    return it


class MonteCarloPage(QWidget):
    def __init__(self, get_settings, parent=None):
        super().__init__(parent)
        self.get_settings = get_settings
        self.worker = None
        self.result = None
        split = QSplitter(Qt.Horizontal)
        QHBoxLayout(self).addWidget(split)

        panel = QWidget()
        pl = QVBoxLayout(panel)
        pl.addWidget(heading("Monte Carlo"))
        info = QLabel("Uses the current Simulation page setup (activity, tags, camera settings and randomness). "
                      "Every trial is a new random swing, seen by each selected camera with its own sensor noise, "
                      "so the cameras are compared on identical swings.")
        info.setWordWrap(True)
        pl.addWidget(info)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet("color:#444; background:#f3f3f3; padding:6px; border-radius:4px;")
        pl.addWidget(self.summary)
        g = QGroupBox("Run")
        f = QFormLayout(g)
        self.n = QSpinBox()
        self.n.setRange(2, 5000)
        self.n.setValue(30)
        self.workers = QSpinBox()
        self.workers.setRange(1, max(1, os.cpu_count() or 1))
        self.workers.setValue(max(1, (os.cpu_count() or 2) - 1))
        self.window_only = QCheckBox("Render only the analysed part of the motion (much faster)")
        self.window_only.setChecked(True)
        f.addRow("Trials (swings)", self.n)
        f.addRow("Parallel workers", self.workers)
        f.addRow("", self.window_only)
        pl.addWidget(g)
        g = QGroupBox("Cameras to compare")
        v = QVBoxLayout(g)
        self.cam_cbs = []
        for i, name in enumerate(CAMERA_NAMES + ["Free orbit"]):
            cb = QCheckBox(name + (" (uses current orbit)" if name == "Free orbit" else ""))
            cb.setProperty("cam", name)
            cb.setChecked(i in (0, 1, 3))
            v.addWidget(cb)
            self.cam_cbs.append(cb)
        pl.addWidget(g)
        row = QHBoxLayout()
        self.run_btn = QPushButton("Run Monte Carlo")
        self.run_btn.setStyleSheet("font-weight:bold; padding:8px 18px;")
        self.run_btn.clicked.connect(self._run)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(lambda: self.worker and self.worker.cancel())
        row.addWidget(self.run_btn)
        row.addWidget(self.cancel_btn)
        pl.addLayout(row)
        self.progress = QProgressBar()
        self.eta = QLabel("")
        pl.addWidget(self.progress)
        pl.addWidget(self.eta)
        pl.addStretch(1)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(panel)
        sc.setMinimumWidth(360)
        split.addWidget(sc)

        right = QWidget()
        rl = QVBoxLayout(right)
        self.reco = QLabel("Results will appear here.")
        self.reco.setWordWrap(True)
        self.reco.setStyleSheet("font-size:13px; padding:6px; background:#eef6ee; border-radius:4px;")
        rl.addWidget(self.reco)
        tabs = QTabWidget()
        rl.addWidget(tabs, 1)
        # ranking table
        w = QWidget()
        wl = QVBoxLayout(w)
        wl.addWidget(QLabel("Camera ranking (lower score = better; score = RMS of the key errors divided by "
                            "their tolerances, + a penalty for failed trials). Cells show bias ± SD of the error."))
        self.rank = QTableWidget()
        self.rank.verticalHeader().setVisible(False)
        wl.addWidget(self.rank)
        wl.addWidget(heading("Injected variation (true values across trials)", 11))
        self.truth_tbl = QTableWidget()
        self.truth_tbl.verticalHeader().setVisible(False)
        wl.addWidget(self.truth_tbl)
        tabs.addTab(w, "Overview")
        # plots
        w = QWidget()
        wl = QVBoxLayout(w)
        r = QHBoxLayout()
        r.addWidget(QLabel("Error histogram for:"))
        self.metric = QComboBox()
        self.metric.currentIndexChanged.connect(self._plot_hist)
        r.addWidget(self.metric)
        r.addStretch(1)
        wl.addLayout(r)
        self.hist = MplCanvas(figsize=(9, 6))
        wl.addWidget(self.hist)
        tabs.addTab(w, "Error distributions")
        w = QWidget()
        wl = QVBoxLayout(w)
        self.bars = MplCanvas(figsize=(9, 6))
        wl.addWidget(self.bars)
        tabs.addTab(w, "Accuracy by camera")
        w = QWidget()
        wl = QVBoxLayout(w)
        self.scatter = MplCanvas(figsize=(9, 6))
        wl.addWidget(self.scatter)
        tabs.addTab(w, "Measured vs truth")
        split.addWidget(right)
        split.setSizes([380, 1100])

    def refresh_summary(self):
        s = self.get_settings()
        r = s.random
        on = [k for k, v in s.enabled_tags.items() if v]
        rnd = "OFF (all trials identical except sensor noise)" if not r.enabled else ", ".join(
            n for n, b in (("motion", r.motion), ("camera/sensor", r.sensor), ("environment", r.env)) if b) or "none"
        self.summary.setText(f"<b>{ACTIVITIES[s.activity].label}</b> · {s.width}×{s.height} @ {s.fps:.0f} fps, "
                             f"1/{s.shutter:.0f} s · tags: {', '.join('#' + str(i) for i in on) or 'none'}"
                             f"{' + floor' if s.floor_tag else ''} · randomness: {rnd}")

    def showEvent(self, e):
        super().showEvent(e)
        self.refresh_summary()

    def _run(self):
        s = self.get_settings()
        cams = [cb.property("cam") for cb in self.cam_cbs if cb.isChecked()]
        if not cams:
            QMessageBox.warning(self, "Monte Carlo", "Select at least one camera.")
            return
        if not s.random.enabled:
            if QMessageBox.question(self, "Monte Carlo", "Randomness is OFF on the Simulation page, so every "
                                    "trial is (almost) the same swing. Run anyway?") != QMessageBox.Yes:
                return
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self._t0 = time.time()
        self.progress.setValue(0)
        self.worker = Worker(run_monte_carlo, s, self.n.value(), cams, self.workers.value(),
                             window_only=self.window_only.isChecked())
        self.worker.progress.connect(self._prog)
        self.worker.finished_ok.connect(self._done)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _prog(self, a, b):
        self.progress.setMaximum(b)
        self.progress.setValue(a)
        el = time.time() - self._t0
        if a:
            self.eta.setText(f"{a}/{b} runs · elapsed {el:.0f} s · remaining ≈ {el / a * (b - a):.0f} s")

    def _failed(self, tb):
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        QMessageBox.critical(self, "Monte Carlo failed", tb)

    def _done(self, res):
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.result = res
        if not res.rows:
            self.reco.setText("No trials completed.")
            return
        self._fill()

    # ------------------------------------------------------------------ results
    def _fill(self):
        res = self.result
        mets = METRICS[res.kind]
        ranking = res.ranking()
        cols = ["#", "Camera", "Score", "Tracked %", "Failed %", "Pos RMS cm"] + [f"{lab} err ({u})" for _, lab, u, _ in mets]
        self.rank.setColumnCount(len(cols))
        self.rank.setHorizontalHeaderLabels(cols)
        self.rank.setRowCount(len(ranking))
        for i, (cam, st) in enumerate(ranking):
            bg = "#dff0d8" if i == 0 else None
            self.rank.setItem(i, 0, _it(str(i + 1), bg=bg))
            self.rank.setItem(i, 1, _it(cam, left=True, bold=i == 0, bg=bg))
            self.rank.setItem(i, 2, _it(f"{st['score']:.2f}", bold=True, bg=bg))
            self.rank.setItem(i, 3, _it(f"{st['det'] * 100:.0f}", bg=bg))
            self.rank.setItem(i, 4, _it(f"{st['fail_frac'] * 100:.0f}", bg=bg))
            self.rank.setItem(i, 5, _it(f"{st['pos_rms']:.2f}", bg=bg))
            for j, (k, lab, u, tol) in enumerate(mets):
                m = st["metrics"][k]
                txt = "—" if not m["n"] else f"{m['bias']:+.2f} ± {m['sd']:.2f}"
                self.rank.setItem(i, 6 + j, _it(txt, bg=bg))
        self.rank.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.rank.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)

        ts = res.truth_stats()
        self.truth_tbl.setColumnCount(5)
        self.truth_tbl.setHorizontalHeaderLabels(["Parameter", "Mean", "SD", "Min", "Max"])
        self.truth_tbl.setRowCount(len(ts))
        for i, (k, d) in enumerate(ts.items()):
            self.truth_tbl.setItem(i, 0, _it(f"{d['label']} ({d['unit']})", left=True))
            for j, kk in enumerate(["mean", "sd", "min", "max"]):
                self.truth_tbl.setItem(i, j + 1, _it(f"{d[kk]:.2f}"))
        self.truth_tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.truth_tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)

        best, bst = ranking[0]
        lines = [f"<b>Best camera: {best}</b> (score {bst['score']:.2f}, tracked {bst['det'] * 100:.0f}% of frames, "
                 f"{bst['fail_frac'] * 100:.0f}% failed trials) over {res.n_trials} trials."]
        parts = []
        for k, lab, u, tol in mets:
            m = bst["metrics"][k]
            if m["n"]:
                parts.append(f"{lab}: RMSE {m['rmse']:.2f} {u}, 95% within ±{m['p95']:.2f} {u}")
        lines.append("Expected accuracy with this camera — " + "; ".join(parts) + ".")
        if len(ranking) > 1:
            worst, wst = ranking[-1]
            lines.append(f"Worst: {worst} (score {wst['score']:.2f}).")
        self.reco.setText("<br>".join(lines))

        self.metric.blockSignals(True)
        self.metric.clear()
        for k, lab, u, tol in mets:
            self.metric.addItem(f"{lab} ({u})", k)
        self.metric.blockSignals(False)
        self._plot_hist()
        self._plot_bars()
        self._plot_scatter()

    def _plot_hist(self):
        res = self.result
        if res is None or self.metric.count() == 0:
            return
        key = self.metric.currentData()
        fig = self.hist.fig
        fig.clear()
        ax = fig.add_subplot(111)
        allv = np.concatenate([res.errors(c, key) for c in res.cameras] + [np.zeros(1)])
        lo, hi = np.percentile(allv, [1, 99]) if len(allv) > 2 else (-1, 1)
        span = max(hi - lo, 1e-3)
        bins = np.linspace(lo - 0.1 * span, hi + 0.1 * span, 30)
        for i, c in enumerate(res.cameras):
            e = res.errors(c, key)
            if len(e):
                ax.hist(np.clip(e, bins[0], bins[-1]), bins=bins, alpha=0.45, color=PALETTE[i % 8],
                        label=f"{c} (μ={e.mean():+.2f}, σ={e.std():.2f})")
        ax.axvline(0, color="k", lw=1)
        unit = [u for k, l, u, t in METRICS[res.kind] if k == key][0]
        ax.set_xlabel(f"measured − truth ({unit})")
        ax.set_ylabel("trials")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        self.hist.draw()

    def _plot_bars(self):
        res = self.result
        st = res.camera_stats()
        mets = METRICS[res.kind]
        fig = self.bars.fig
        fig.clear()
        n = len(mets) + 1
        cams = res.cameras
        for j, (k, lab, u, tol) in enumerate(mets):
            ax = fig.add_subplot(2, (n + 1) // 2, j + 1)
            vals = [st[c]["metrics"][k]["rmse"] for c in cams]
            ax.bar(range(len(cams)), vals, color=[PALETTE[i % 8] for i in range(len(cams))])
            ax.set_title(f"{lab} RMSE ({u})", fontsize=9)
            ax.set_xticks(range(len(cams)))
            ax.set_xticklabels([c.split(" (")[0] for c in cams], rotation=35, ha="right", fontsize=7)
            ax.grid(alpha=0.3, axis="y")
        ax = fig.add_subplot(2, (n + 1) // 2, n)
        ax.bar(range(len(cams)), [st[c]["det"] * 100 for c in cams], color=[PALETTE[i % 8] for i in range(len(cams))])
        ax.set_title("Frames tracked (%)", fontsize=9)
        ax.set_ylim(0, 100)
        ax.set_xticks(range(len(cams)))
        ax.set_xticklabels([c.split(" (")[0] for c in cams], rotation=35, ha="right", fontsize=7)
        ax.grid(alpha=0.3, axis="y")
        self.bars.draw()

    def _plot_scatter(self):
        res = self.result
        mets = METRICS[res.kind]
        fig = self.scatter.fig
        fig.clear()
        n = len(mets)
        for j, (k, lab, u, tol) in enumerate(mets):
            ax = fig.add_subplot(2, (n + 1) // 2, j + 1)
            lo, hi = np.inf, -np.inf
            for i, c in enumerate(res.cameras):
                rows = [r for r in res.rows_for(c) if r["meas"].get(k) is not None and r["truth"].get(k) is not None]
                tv = np.array([r["truth"][k] for r in rows])
                mv = np.array([r["meas"][k] for r in rows])
                if len(tv):
                    ax.scatter(tv, mv, s=10, alpha=0.7, color=PALETTE[i % 8], label=c.split(" (")[0])
                    lo, hi = min(lo, tv.min()), max(hi, tv.max())
            if np.isfinite(lo):
                ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
            ax.set_title(f"{lab} ({u})", fontsize=9)
            ax.set_xlabel("truth", fontsize=8)
            ax.set_ylabel("measured", fontsize=8)
            ax.grid(alpha=0.3)
            if j == 0:
                ax.legend(fontsize=7)
        self.scatter.draw()
