# SwingTrack — AprilTag swing analysis

Tracks AprilTags (family **tag36h11**) mounted on sports equipment and measures
**swing speed, swing path and swing plane**. It works in two modes:

* **Simulation**: a wooden-mannequin athlete performs a golf swing, baseball swing,
  pickleball forehand or toe-touch stretch. Several virtual cameras render real
  pixels of the tags (with perspective, motion blur, rolling shutter, lighting,
  occlusion and noise). The **same detector and analysis** used for real video
  then runs on those frames and is compared against ground truth. Randomness can be
  injected, and a Monte Carlo runs many trials and ranks the camera positions.
* **Real video**: load one recorded camera view and get the same analysis.

## Running

Double-click `run.bat`. On first run it creates a Python virtual environment in
`%USERPROFILE%\venvs\apdp`, outside OneDrive, so OneDrive doesn't sync thousands of
package files. You can also run it by hand:

```
C:\Users\<you>\venvs\apdp\Scripts\python.exe main.py
```

## Pages

| Page | What it does |
|---|---|
| Home | Choose **Simulation** or **Real video** (plus the calibration link) |
| Simulation | Activity dropdown, athlete height, camera view (7 presets + free orbit), resolution / FOV / fps / shutter / rolling shutter, tag checkboxes and sizes, randomness, then **Run simulation**. Scrub or play the frames with detection overlays (green = tag used, red trail = measured, blue = truth) |
| Analysis | Parameter table (measured / truth / error in sim), tracking quality, and plots: speed vs. time, 3-D path with the fitted plane, top view, and down-the-line view |
| Monte Carlo | N random swings × the selected cameras, using identical swings for every camera. Shows a ranking table with the **best camera**, bias ± SD per metric, error histograms, RMSE bars, measured-vs-truth scatter, and the spread of the injected (true) parameters |
| Real video | Load a video, choose a calibration profile (or estimate from FOV), tick the tags that are physically on the equipment, then **Track & analyse** |
| Calibration | Generate a printable checkerboard (PDF/PNG), load a calibration video, calibrate, and save a camera profile |

## Conventions

* World: **+x = target direction**, +z = up, and the athlete stands on the +y side of the ball
  (facing −y). For real video, lay the **floor tag (ID 0)** flat with its printed x-axis
  (image right) pointing at the target and the top of the image toward the athlete.
  Without a floor tag, the camera is assumed to be level and square to the target line.
* **Impact** = the instant of peak head speed, from a parabola fitted over ±30 ms.
* **Path** is the horizontal direction of head travel at impact (+ = in-to-out).
  **Attack** is the vertical direction (+ = upward). **Plane** is the inclination of the
  best-fit plane through the downswing (top of backswing → impact).
* Toe touch: the fingertip is the wrist-band pose plus the hand length along the forearm.
  Heights are measured above the floor tag. Reach is measured from the toe line
  (floor tag centre + toe offset).

## Tag IDs (ideal simulated layouts; untick tags to mimic a real 1–2 tag setup)

| Equipment | IDs |
|---|---|
| Floor reference | 0 (150 mm) |
| Golf club | 1–4 shaft cube (40 mm), 5 club head back, 6 club head top line, 7 grip end cap |
| Baseball bat | 11–14 barrel sleeve, 17–20 handle sleeve, 15 barrel end cap, 16 knob |
| Pickleball paddle | 21/22 face centre front/back (80 mm), 23/24 throat front/back, 25 handle butt |
| Wrist band (toe touch) | 31 outer, 32 thumb side, 33 pinky side (30 mm) |

## Pipeline

1. **Detection**: a fast decimated full-frame pass with `pupil-apriltags`, plus a
   full-resolution pass in a region of interest around where the equipment was in the
   last frame.
2. **Pose**: IPPE pose for each tag and multi-tag PnP refinement. The planar-tag flip
   ambiguity is resolved over the whole sequence (Viterbi on rotation continuity), and
   tags seen at more than 75° from face-on are dropped.
3. **Clean-up**: leave-one-out local-quadratic outlier rejection, gaps up to 40 ms
   bridged with a cubic, then a cubic Savitzky–Golay filter (30 ms) for position and
   velocity.
4. **Parameters**: peak speed, impact direction (central chord ±10 ms), plane fit (SVD),
   and phase timing.

## Early findings from the simulator

These are observations so far, not final conclusions. Check them with the Monte Carlo
before relying on them.

* **Tag size in pixels is the main constraint.** tag36h11 needs roughly 20+ px across the
  black square to decode reliably. With the camera about 4.5 m away (needed to fit a full
  golf swing in frame at a 60° FOV), a 40 mm tag is only about 14 px at 1080p but about
  28 px at 4K. Golf and baseball therefore default to 4K; pickleball (80 mm face tags) and
  the toe touch work at 1080p.
* **Frame rate:** 240 fps is accurate for all swings. 120 fps is usable. At 60 fps, golf and
  baseball speeds are badly wrong.
* **Shutter:** use 1/4000 s or faster. At 1/1000 s, motion blur loses the tags around impact.
* **A single tag seen face-on** has a poorly determined orientation (the classic planar
  ambiguity). Two tags at an angle to each other, like a corner block or a sleeve rotated
  45°, fix this.
* **Camera choice matters per sport.** For example, the face-on camera sees the pickleball
  paddle edge-on at impact.

## Real video notes

* **Your own tag:** on the Real video page, "Your own tag" accepts a single tag of any family
  (e.g. a printed tag25h9), its ID and its black-square size. It is assumed to sit at the
  equipment's primary mount (pickleball: centre of the front face). Families other than tag36h11
  get an internal ID offset, so they never clash with the app's own tag IDs.
* **Target direction without a floor tag:** right, left, away from or toward the camera.
* **Low frame rate (< 100 fps):** the fastest part of a swing is usually too blurred to detect.
  The analysis then only rejects physically impossible jumps and bridges gaps of up to 350 ms
  with a spline, and it warns that speeds are estimates. For real numbers, film in slo-mo at
  240 fps (e.g. iPhone 1080p Slo-mo) and calibrate in the same mode.

## Tools

| Script | Purpose |
|---|---|
| `tools/make_supercut.py` | ~30 s 1080p supercut of the four simulations (`media/SwingTrack_supercut.mp4`) |
| `tools/split_swings.py` | Split long recordings into one clip per swing (tracks the tag, finds fast motion, skips frames where the lens is covered) and write `swings.csv` |
| `tools/make_real_supercut.py` | Real swings with tracking overlays followed by their Analysis page |

## Tag mounting instructions

**TBD.** These will be written once the Monte Carlo studies identify the best one- and
two-tag layouts and camera positions.
