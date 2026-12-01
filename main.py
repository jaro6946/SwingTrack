"""SwingTrack launcher.  Run:  python main.py"""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()          # Monte Carlo uses worker processes (Windows spawn)
    from swingtrack.gui.app import main
    sys.exit(main())
