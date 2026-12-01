"""Analysis page: swing / stretch parameters, tracking quality and plots."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QHBoxLayout, QHeaderView, QLabel, QSplitter, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from ..tags import tag_label
from .widgets import MplCanvas, heading

C_MEAS = "#d62728"
C_TRUTH = "#1f77b4"
C_RAW = "#999999"


def _item(text, align=Qt.AlignRight | Qt.AlignVCenter, color=None, bold=False):
    it = QTableWidgetItem(text)
    it.setTextAlignment(align)
    it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
    if color:
        it.setForeground(QColor(color))
    if bold:
        f = it.font()
        f.setBold(True)
        it.setFont(f)
    return it


class AnalysisPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        self.title = heading("Analysis", 15)
        self.subtitle = QLabel("Run a simulation or process a video to see results here.")
        self.subtitle.setWordWrap(True)
        lay.addWidget(self.title)
        lay.addWidget(self.subtitle)
        split = QSplitter(Qt.Horizontal)
        lay.addWidget(split, 1)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(heading("Parameters", 12))
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Parameter", "Measured", "Truth", "Error"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for c in (1, 2, 3):
            self.table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeToContents)
        ll.addWidget(self.table, 3)
        ll.addWidget(heading("Tracking quality", 12))
        self.quality = QTableWidget(0, 2)
        self.quality.horizontalHeader().setVisible(False)
        self.quality.verticalHeader().setVisible(False)
        self.quality.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.quality.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        ll.addWidget(self.quality, 2)
        self.notes = QLabel("")
        self.notes.setWordWrap(True)
        self.notes.setStyleSheet("color:#555;")
        ll.addWidget(self.notes)
        split.addWidget(left)

        self.plot = MplCanvas(figsize=(10, 8))
        split.addWidget(self.plot)
        split.setSizes([480, 1000])

    # ------------------------------------------------------------------ fill
    def set_result(self, r):
        sim = hasattr(r, "truth")
        meas = r.meas
        truth = r.truth if sim else None
        act = r.activity
        src = f"Simulation · camera: {r.camera_name}" if sim else f"Real video · {Path(r.info.path).name}"
        self.title.setText(f"Analysis — {act.label}")
        self.subtitle.setText(f"{src} · tracked point: {act.tracked_label} · reference frame: {r.track.frame_ref}"
                              + (f"   ⚠ {meas.message}" if meas.message else ""))
        self.table.setColumnHidden(2, not sim)
        self.table.setColumnHidden(3, not sim)
        self.table.setRowCount(len(meas.params))
        for row, p in enumerate(meas.params):
            unit = f" {p.unit}" if p.unit and not p.unit.startswith(":") else (p.unit or "")
            self.table.setItem(row, 0, _item(p.label + (f"  [{p.unit}]" if p.unit else ""), Qt.AlignLeft | Qt.AlignVCenter))
            self.table.setItem(row, 1, _item(p.text(), bold=True))
            if sim:
                tv = truth.get(p.key)
                self.table.setItem(row, 2, _item("—" if tv is None or not np.isfinite(tv) else p.fmt.format(tv), color="#1f4f8f"))
                if p.value is not None and tv is not None and np.isfinite(p.value) and np.isfinite(tv):
                    e = p.value - tv
                    self.table.setItem(row, 3, _item(("+" if e >= 0 else "") + p.fmt.format(e)))
                else:
                    self.table.setItem(row, 3, _item("—"))
        # quality
        tr = r.track
        n = len(tr.times)
        q = [("Frames analysed", f"{n}"),
             ("Frame rate", f"{1 / np.median(np.diff(tr.times)):.0f} fps" if n > 2 else "—"),
             ("Frames with equipment pose", f"{tr.detection_rate * 100:.0f} %"),
             ("Mean tags used per tracked frame", f"{np.mean(tr.n_tags[tr.n_tags > 0]):.2f}" if (tr.n_tags > 0).any() else "—"),
             ("Mean reprojection error", f"{np.nanmean(tr.rms):.2f} px" if np.isfinite(tr.rms).any() else "—"),
             ("Reference frame", tr.frame_ref)]
        counts = {}
        for rec in tr.records:
            if rec.body is not None:
                for tid in rec.body.tag_ids:
                    counts[tid] = counts.get(tid, 0) + 1
        if counts:
            q.append(("Frames each tag was used", ", ".join(f"#{tag_label(k)}: {v}" for k, v in sorted(counts.items()))))
        if sim:
            q.append(("3-D position RMS error vs truth", f"{r.pos_rms_cm:.2f} cm"))
            mp = r.motion
            q.append(("Injected motion (speed × / plane / path)",
                      f"{mp.speed_scale:.3f} / {mp.plane_offset_deg:+.1f}° / {mp.path_deg:+.1f}°"))
            q.append(("Sensor (noise σ / shutter)", f"{r.env.noise_sigma:.1f} / 1/{1 / r.env.exposure:.0f} s"
                      if r.env.exposure > 0 else f"{r.env.noise_sigma:.1f}"))
        self.quality.setRowCount(len(q))
        for i, (a, b) in enumerate(q):
            self.quality.setItem(i, 0, _item(a, Qt.AlignLeft | Qt.AlignVCenter))
            self.quality.setItem(i, 1, _item(b))
        if r.kind == "swing":
            self.notes.setText("Conventions: +x = target direction, athlete on the +y side of the ball. "
                               "Impact = instant of peak head speed. Path + = in-to-out. Attack + = upward. "
                               "Plane = inclination of the best-fit plane through the downswing (top → impact). "
                               "Downswing / backswing times are approximate (phase detection from speed).")
        else:
            self.notes.setText("Fingertip = wrist-band pose + hand length along the forearm. "
                               "Heights are above the floor tag plane; reach is measured from the toe line "
                               "(floor tag centre + toe offset). Movement units = number of speed peaks (1 = one smooth motion).")
        self._plot(r, sim)

    # ------------------------------------------------------------------ plots
    def _plot(self, r, sim):
        fig = self.plot.fig
        fig.clear()
        meas = r.meas
        t = meas.times
        if r.kind == "swing":
            ax1 = fig.add_subplot(2, 2, 1)
            if sim:
                tv = np.linalg.norm(np.gradient(r.truth_pts, r.truth_times, axis=0), axis=1)
                ax1.plot(r.truth_times, tv, color=C_TRUTH, lw=1.5, label="truth")
            ax1.plot(t, meas.speed, ".-", color=C_MEAS, ms=3, lw=1, label="measured")
            for name, tt in meas.events.items():
                ax1.axvline(tt, color="#888", ls="--", lw=0.8)
                ax1.text(tt, ax1.get_ylim()[1] * 0.95 if ax1.get_ylim()[1] > 0 else 1, f" {name}", fontsize=8, color="#555")
            ax1.set_xlabel("time (s)")
            ax1.set_ylabel("head speed (m/s)")
            ax1.set_title("Head speed")
            ax1.legend(fontsize=8)
            ax1.grid(alpha=0.3)

            ax2 = fig.add_subplot(2, 2, 2, projection="3d")
            P = meas.pos
            if sim:
                ax2.plot(*r.truth_pts.T, color=C_TRUTH, lw=1, label="truth")
            if meas.raw_pos is not None:
                ax2.scatter(*meas.raw_pos.T, s=2, color=C_RAW, label="raw tag fixes")
            ax2.plot(*P.T, color=C_MEAS, lw=1.5, label="measured")
            if meas.plane is not None:
                c, n = meas.plane
                u = np.cross(n, [0, 0, 1.0])
                if np.linalg.norm(u) < 1e-6:
                    u = np.array([1.0, 0, 0])
                u /= np.linalg.norm(u)
                w = np.cross(n, u)
                g = np.linspace(-1, 1, 2)
                A, B = np.meshgrid(g, g)
                X = c[0] + 1.0 * (A * u[0] + B * w[0])
                Y = c[1] + 1.0 * (A * u[1] + B * w[1])
                Z = c[2] + 1.0 * (A * u[2] + B * w[2])
                ax2.plot_surface(X, Y, Z, alpha=0.15, color=C_MEAS)
            ax2.set_xlabel("x → target (m)")
            ax2.set_ylabel("y (m)")
            ax2.set_zlabel("z up (m)")
            ax2.set_title("3-D head path + fitted downswing plane")
            _equal3d(ax2, P if np.isfinite(P).any() else r.truth_pts if sim else P)
            ax2.legend(fontsize=7, loc="upper left")

            ax3 = fig.add_subplot(2, 2, 3)
            if sim:
                ax3.plot(r.truth_pts[:, 0], r.truth_pts[:, 1], color=C_TRUTH, lw=1)
            ax3.plot(P[:, 0], P[:, 1], color=C_MEAS, lw=1.5)
            self._impact_arrow(ax3, meas, 0, 1)
            ax3.set_aspect("equal", adjustable="datalim")
            ax3.set_xlabel("x → target (m)")
            ax3.set_ylabel("y (m)  (athlete side +)")
            ax3.set_title("Top view (swing path)")
            ax3.grid(alpha=0.3)

            ax4 = fig.add_subplot(2, 2, 4)
            if sim:
                ax4.plot(r.truth_pts[:, 1], r.truth_pts[:, 2], color=C_TRUTH, lw=1)
            ax4.plot(P[:, 1], P[:, 2], color=C_MEAS, lw=1.5)
            self._impact_arrow(ax4, meas, 1, 2)
            ax4.set_aspect("equal", adjustable="datalim")
            ax4.set_xlabel("y (m)")
            ax4.set_ylabel("z up (m)")
            ax4.set_title("Down-the-line view (plane)")
            ax4.grid(alpha=0.3)
        else:
            P = meas.pos
            ax1 = fig.add_subplot(2, 2, 1)
            if sim:
                ax1.plot(r.truth_times, r.truth_pts[:, 2] * 100, color=C_TRUTH, label="truth")
            ax1.plot(t, P[:, 2] * 100, color=C_MEAS, label="measured")
            ax1.axhline(0, color="k", lw=0.8)
            for name, tt in meas.events.items():
                ax1.axvline(tt, color="#888", ls="--", lw=0.8)
            ax1.set_xlabel("time (s)")
            ax1.set_ylabel("fingertip height (cm)")
            ax1.set_title("Fingertip height")
            ax1.legend(fontsize=8)
            ax1.grid(alpha=0.3)
            ax2 = fig.add_subplot(2, 2, 2)
            if sim:
                tv = np.linalg.norm(np.gradient(r.truth_pts, r.truth_times, axis=0), axis=1)
                ax2.plot(r.truth_times, tv, color=C_TRUTH)
            ax2.plot(t, meas.speed, color=C_MEAS)
            ax2.set_xlabel("time (s)")
            ax2.set_ylabel("speed (m/s)")
            ax2.set_title("Fingertip speed")
            ax2.grid(alpha=0.3)
            ax3 = fig.add_subplot(2, 2, 3)
            if sim:
                ax3.plot(-r.truth_pts[:, 1], r.truth_pts[:, 2], color=C_TRUTH)
            ax3.plot(-P[:, 1], P[:, 2], color=C_MEAS)
            ty = getattr(r.activity, "toe_y", None) if sim else r.settings.toe_offset
            if ty is not None and (sim or r.track.frame_ref == "floor tag"):
                ax3.axvline(-ty, color="green", ls="--", lw=1)
                ax3.text(-ty, 0.02, " toe line", color="green", fontsize=8)
            ax3.axhline(0, color="k", lw=0.8)
            ax3.set_aspect("equal", adjustable="datalim")
            ax3.set_xlabel("forward (m)")
            ax3.set_ylabel("height (m)")
            ax3.set_title("Side view of fingertip path")
            ax3.grid(alpha=0.3)
            ax4 = fig.add_subplot(2, 2, 4)
            if sim:
                ax4.plot(r.truth_pts[:, 0], r.truth_pts[:, 2], color=C_TRUTH)
            ax4.plot(P[:, 0], P[:, 2], color=C_MEAS)
            ax4.set_aspect("equal", adjustable="datalim")
            ax4.set_xlabel("lateral x (m)")
            ax4.set_ylabel("height (m)")
            ax4.set_title("Front view of fingertip path")
            ax4.grid(alpha=0.3)
        self.plot.draw()

    @staticmethod
    def _impact_arrow(ax, meas, i, j):
        ti = meas.events.get("impact")
        if ti is None:
            return
        k = int(np.argmin(np.abs(meas.times - ti)))
        p, v = meas.pos[k], meas.vel[k]
        if np.all(np.isfinite(p)) and np.all(np.isfinite(v)):
            s = 0.25 / max(np.linalg.norm(v[[i, j]]), 1e-6)
            ax.annotate("", (p[i] + v[i] * s, p[j] + v[j] * s), (p[i], p[j]),
                        arrowprops=dict(arrowstyle="->", color="k", lw=1.5))
            ax.plot(p[i], p[j], "ko", ms=4)


def _equal3d(ax, P):
    P = P[np.isfinite(P[:, 0])]
    if len(P) == 0:
        return
    c = (P.max(0) + P.min(0)) / 2
    r = (P.max(0) - P.min(0)).max() / 2 + 0.05
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(max(0, c[2] - r), c[2] + r)
