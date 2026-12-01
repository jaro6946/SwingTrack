"""Main window: home (choose Simulation or Real video) + pages."""
from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QFont
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QMainWindow, QPushButton, QStackedWidget, QToolBar,
                               QVBoxLayout, QWidget)

from .analysis_page import AnalysisPage
from .calib_page import CalibrationPage
from .mc_page import MonteCarloPage
from .real_page import RealVideoPage
from .sim_page import SimPage


class HomePage(QWidget):
    def __init__(self, go, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.addStretch(1)
        t = QLabel("SwingTrack")
        f = QFont()
        f.setPointSize(30)
        f.setBold(True)
        t.setFont(f)
        t.setAlignment(Qt.AlignCenter)
        lay.addWidget(t)
        s = QLabel("AprilTag-based swing analysis — swing path, swing plane and speed of sports equipment")
        s.setAlignment(Qt.AlignCenter)
        s.setStyleSheet("color:#555; font-size:14px;")
        lay.addWidget(s)
        lay.addSpacing(40)
        row = QHBoxLayout()
        row.addStretch(1)
        for title, desc, page in [
            ("Simulation", "Wooden-doll athlete · golf, baseball, pickleball, toe-touch\n"
                           "multiple virtual cameras · randomness · Monte Carlo", "sim"),
            ("Real video", "Load one recorded camera view\nsame tag tracking + analysis", "real")]:
            b = QPushButton(f"{title}\n\n{desc}")
            b.setMinimumSize(380, 190)
            b.setStyleSheet("QPushButton{font-size:15px; border:2px solid #4a7; border-radius:12px; background:#f6fbf7;}"
                            "QPushButton:hover{background:#e4f4e8;}")
            b.clicked.connect(lambda _=False, p=page: go(p))
            row.addWidget(b)
            row.addSpacing(30)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addSpacing(25)
        c = QPushButton("Camera calibration (for real video)…")
        c.setFlat(True)
        c.setStyleSheet("color:#2a6; font-size:13px; text-decoration:underline;")
        c.clicked.connect(lambda: go("calib"))
        lay.addWidget(c, alignment=Qt.AlignCenter)
        lay.addStretch(2)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SwingTrack — Advanced Product Design Project")
        # fit the screen it opens on (laptops / 125-150 % scaling have little room)
        scr = QApplication.primaryScreen()
        if scr is not None:
            g = scr.availableGeometry()
            self.resize(min(1600, int(g.width() * 0.95)), min(980, int(g.height() * 0.92)))
            self.move(g.x() + (g.width() - self.width()) // 2, g.y() + (g.height() - self.height()) // 2)
        else:
            self.resize(1280, 760)
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.home = HomePage(self.go)
        self.sim = SimPage()
        self.real = RealVideoPage()
        self.analysis = AnalysisPage()
        self.mc = MonteCarloPage(self.sim.current_settings)
        self.calib = CalibrationPage()
        self.pages = dict(home=self.home, sim=self.sim, real=self.real, analysis=self.analysis, mc=self.mc,
                          calib=self.calib)
        for p in self.pages.values():
            self.stack.addWidget(p)

        tb = QToolBar("Navigation")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.addToolBar(tb)
        self.actions = {}
        for key, label in [("home", "⌂ Home"), ("sim", "Simulation"), ("real", "Real video"),
                           ("analysis", "Analysis"), ("mc", "Monte Carlo"), ("calib", "Calibration")]:
            a = QAction(label, self)
            a.setCheckable(True)
            a.triggered.connect(lambda _=False, k=key: self.go(k))
            tb.addAction(a)
            self.actions[key] = a

        self.sim.analysis_ready.connect(self.analysis.set_result)
        self.sim.show_analysis.connect(lambda: self.go("analysis"))
        self.sim.open_monte_carlo.connect(lambda: self.go("mc"))
        self.real.analysis_ready.connect(self.analysis.set_result)
        self.real.show_analysis.connect(lambda: self.go("analysis"))
        self.go("home")

    def go(self, key):
        self.stack.setCurrentWidget(self.pages[key])
        for k, a in self.actions.items():
            a.setChecked(k == key)
        if key == "mc":
            self.mc.refresh_summary()


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    from pathlib import Path
    from PySide6.QtGui import QIcon
    ico = Path(__file__).resolve().parents[2] / "assets" / "swingtrack.ico"
    if ico.exists():
        app.setWindowIcon(QIcon(str(ico)))
    try:  # own taskbar group/icon instead of python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SwingTrack.App")
    except Exception:
        pass
    w = MainWindow()
    w.showMaximized()
    return app.exec()
