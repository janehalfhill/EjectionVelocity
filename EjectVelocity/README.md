# Eject velocity

Measures the **ejection velocity** of particles in Phantom high-speed videos
(`.tif` stack or `.avi` video, with an optional `.chd` header) of the backlit tank: the launch speed of the first
particles that come out of the core when it fragments.

```bash
pip install -r requirements.txt
python3 eject_velocity.py                       # asks for the video and frames; detects source and scale
python3 eject_velocity.py video.tif --start 40 --end 160
python3 eject_velocity.py video.avi --start 40 --end 160
python3 eject_velocity.py video.avi --start 40 --end 160 --parallel
python3 eject_velocity.py video.avi --start 40 --end 160 --um-per-px 254  # manual scale override
python3 eject_velocity.py video.avi --colleague-windows /path/to/Colleague_Observation_Windows.csv
python3 eject_velocity.py -h                    # all options
```

* AVI decoding uses `opencv-python-headless` (installed by `pip install -r requirements.txt`).
* Frame rate: read from the `.chd` next to the video (`--fps` overrides it). Without a
  `.chd` the script asks for it (Enter = 10000 fps).
* Source and scale: by default, the script detects the dark source hole between its bright
  rims in each video. It uses the hole center for the source x-coordinate and its known
  **27.7 mm major diameter** to calculate µm/px. This is a uniform image scale; the camera
  setup should remain fixed. Use `--source-x` and/or `--um-per-px` to override the automatic
  values. If the hole cannot be detected consistently, the script stops and asks for manual
  values rather than silently using an assumed scale. `--scale-err` overrides the scale
  uncertainty (estimated from the fit, with a 5% minimum, by default).
* **Parallel detection:** sequential processing is the default. Add `--parallel` to use
  four worker threads for independent per-frame detection; omit it to run sequentially.
  Detection is the most expensive stage, while tracking, joining and reporting remain
  sequential, so the overall speedup depends on the video and machine.
* Frames are 0-based (Fiji slice N = frame N-1). By default, processing stops before
  absolute frame 800 (frames 0-799); use `--end FRAME` to change the limit or
  `--full-video` to process the entire video.

## What the script does

1. **Detects** dark specks against the backlight. The background is the running
   median of the neighbouring frames, so LED panels, dirt and anything static disappear;
   only places with enough light (above the camera's black level, measured from the
   video) are searched. The noise is measured separately for each brightness level, so
   dim areas (e.g. inside a dark plume) and bright LEDs each get the right threshold.
   Specks are searched at two broad sizes: small round ones, and larger or motion-blurred
   (elongated) ones, which give one detection each instead of several pieces. For
   high-confidence accepted tracks only, size is then refined locally on a few strong
   detections using a multi-scale LoG fit and the particle width perpendicular to motion.
   This avoids a multi-scale full-frame search and rejects tracks whose size estimates
   are unstable.
2. **Tracks** them frame to frame (constant-velocity prediction). A new track's first link
   is checked against the next two frames, so in dense videos a fast particle is not
   paired with a random nearby speck. Tracks start only on clear detections but may
   continue through fainter ones.
3. **Joins** the pieces of a particle across the dark gaps between the LED panels
   (same line, same speed, missed frames where it could not be seen).
4. **Checks** every track: straight, steady flight (scatter across the path counts fully,
   along the path less for fast particles, whose blurred centre is less sharp); and a
   *continuation test* - a real
   particle's track ends where it leaves the light, a chance alignment of noise ends in
   the middle of a lit area.
5. **Extrapolates** each particle back to the center of the detected source hole
   (`--source-x` overrides its x-coordinate): this gives its **launch time** and
   **launch speed**. The hole's known diameter calibrates the scale unless
   `--um-per-px` is supplied. Air drag is measured from the long tracks of
   fast particles (at least 60% of the speed of the first ones out; small, slow particles later in the video
   slow down much more and are not used); the best estimate is applied, and the report
   gives the size of the correction and its uncertainty (a systematic shared by all
   particles, not included in the SEM).
   Automatic calibration tests several gamma adjustments and selects a spatially
   consistent aperture closest to the nominal 250 µm/px scale. The report includes the
   selected gamma; verify the detected diameter against a physical reference.
6. **Ejection velocity** is reported as two headline means: the first up to 10 eligible
   **small particles (<1 mm)** and the first up to 10 eligible **large particles (>2 mm)**,
   each ordered by launch time. `--n-first` changes the count independently for both
   classes. Sizes use the calibrated, refined apparent diameter; uncertain sizes and the
   1-2 mm middle band are not included in either headline mean. The prior all-size first-N
   mean is retained as a clearly labelled secondary comparison and still includes the
   middle band. Tracks whose speed
   disagrees with particles launched at the same time, weak 5-point tracks, tracks that
   random specks could have made (see below), tracks whose path back to the source misses
   the core (the height range long tracks come from, `--core-margin`), and tracks launched
   with fewer than 2 other particles within 10 frames (`--iso-gap`; a lone "particle" long
   before the ejection is almost always noise) are left out of the averages (marked `x`,
   with the reason). Particles are numbered in launch order with the counted ones first;
   the report and `summary.csv` identify membership in each headline group. A separate
   first-wave-bounded mean also includes every eligible particle in each size class whose
   extrapolated launch frame is no later than the detected first-wave end; it reports no
   result when that wave contains no eligible particles of a size class. This supplemental
   result does not replace the full analysis-window first-N headlines; processing itself
   stops at the configured end frame (800 by default).
   When `--colleague-windows CSV` is supplied, a further, separate comparison selects
   accepted size-class tracks with at least one observed point inside the experiment's
   expanded colleague time window. The CSV columns are `experiment_id,start_seconds,end_seconds`;
   the script expands the total time-window width to 1.5x, centered on the colleague's
   original interval. This compares observed track times, not extrapolated launch times.
7. **Null test**: the whole tracker is run again looking for particles moving the
   *opposite* way; whatever it finds is chance, which estimates the false-track rate.
8. **Chance test**: in dense videos (hundreds of specks per frame) random specks can line
   up into a short, slow "track", and a slow track far from the source extrapolates back
   to an impossibly early launch - it would then be counted among the first out. Each
   track gets the probability that specks at the local density would give its points by
   chance; it must beat ~95 % of the chance tracks the null test found in the same video
   (the cut is printed as `chance : ...`; `--chance-cut` sets it by hand). Tracks that
   fail are marked `x` ("could be chance" in the viewer) and left out of the averages.
   `track_gallery.png` shows only the tracks that are counted.

## The numbers in the report

| | one particle | headline groups and all particles combined |
|---|---|---|
| **ejection velocity** | its launch speed: the track extrapolated back to the source (with the drag correction) | **two headline means**: first up to 10 small (<1 mm) and first up to 10 large (>2 mm); separate first-wave-bounded means by size; a secondary all-size first-10 comparison and the mean over all particles |
| **average velocity** | its mean speed along its track (distance / time in the frame) | the mean over all particles |

Each comes with its error. The all-particle means depend on which particles are included:
particles launched later are slower, and the slow cloud that follows the ejection has
thousands of particles, so it dominates them. The report therefore also lists both
velocities **by launch time**, and `--avg-until FRAME` limits the all-particle means to
particles launched up to that frame (e.g. `--avg-until 119` for this video: the ~50
particles of the ejection, not the slow cloud).
The per-particle numbers are in `summary.csv` and in the report table.
The report and `size_velocity_by_time.csv` also group accepted, confidently sized
particles by half-Phi class and launch-time interval, with the track count, median launch
speed, and fastest validated launch speed in each bin. `launch_history.png` colors
accepted tracks by Phi; excluded or size-uncertain tracks are shown separately.

Fast particles (more than ~55 px/frame) are on each LED panel for only 2-3 frames; a
separate line search finds them (straight line across the panels, runs of consecutive
frames, and a test that chance could not have produced the hits).

## Results (in `<video name>_velocity/`)

| file | what |
|---|---|
| `report.txt` | **Small and large initial ejection velocities** with separate error budgets; first-wave and optional colleague-window comparisons; secondary all-size comparison; measured speeds; null test; one line per particle in launch order |
| `ejection_velocity.csv` | per-video small- and large-particle means and errors, first-wave and optional colleague-window results, plus the labelled all-size comparison (see `--append-to`) |
| `launch_history.png` | launch speed vs launch time + when particles left the source |
| `track_gallery.png` | crops of both headline groups first (small red, large blue), then other counted tracks as space allows. **Look at this**: the same speck should sit between the red ticks in every crop |
| `speed_vs_time.png` | measured speeds over time, with the cross-correlation check |
| `summary.csv` | one row per particle: launch frame, launch speed, measured speed, size in mm/Phi, size group and membership flags for headline, first-wave, and optional colleague-window cohorts |
| `tracks.csv` | every point of every track, including the coarse detection scale |
| `size_velocity_by_time.csv` | validated launch-speed summaries by Phi-size and launch-time bins |
| `tracks_map.png`, `overlay_*.png` | tracks drawn on the video |

## Tracking viewer

When the analysis finishes a window opens. On the left, the video with every tracked
particle circled: **red = the small (<1 mm) headline group**, **blue = the large (>2 mm)
headline group**, purple = tracks in the secondary all-size first-N group only, orange = other counted
particles, grey = left out of the averages. These colors are used in the tracking viewer,
overlays, track map, gallery labels, and saved video; `launch_history.png` uses size/Phi
colors. The selected particle is
drawn thick and labelled, with its path and a dotted line back to the source. On the
right, the **Results** card (both size-specific ejection velocities with their errors, the
secondary all-size value, all-particle ejection and average velocities, mean size in Phi
across confidently sized accepted tracks, and the **fastest and slowest
particle** with a *Show* button for each) and the **Selected particle** card (zoom,
launch frame, ejection and average velocity with errors, Phi size, frames, direction,
scatter). Phi sizes are refined locally for accepted tracks from up to five strong
detections. A multi-scale LoG fit estimates the particle's local scale, and its measured
width perpendicular to motion reduces motion-blur bias. Estimates must be consistent
across at least three detections or the size is marked uncertain. This avoids applying
the multi-scale size search to every pixel in every frame. Sizes require a spatial
calibration (`--um-per-px`); without one the viewer shows "not calibrated". This dashboard uses
`Phi = log2(diameter_mm)`: 0 Phi is 1 mm, +1 Phi is 2 mm, and -1 Phi is 0.5 mm.
Both positive and negative values are valid, and neither sign is clamped. Treat these
as approximate image-based size classes, not direct physical measurements.

The selected particle card shows the observed track interval in seconds since frame 0
of the original video (not the first frame selected for analysis). Turn on `l` labels
to show the same interval alongside each visible tracking line. This gives a consistent
time reference across videos; compare plume timing relative to that shared video clock.

Three views (buttons above the image, or `v`): **All tracks**, **Size groups**, and
**Selected only** - for crowded frames, where only the particle you picked is drawn.

| key / mouse | action |
|---|---|
| click a particle | select it |
| n / p | next / previous particle in launch order (#0 = first out of the core) |
| left / right, up / down | previous / next frame, 10 frames |
| space | play / pause |
| v | change view |
| mouse wheel | zoom the image |
| z | zoom on the selected particle (and follow it); again to undo |
| r | reset the zoom |
| a | go to where the selected particle appears |
| l | numbers on all particles on / off |
| + / - | brighter / darker image |
| q | close |

A dashed circle means the particle was not detected in that frame (position
interpolated). `--no-viewer` skips the window; without a screen (SSH) use
`--save-video` to get the tracking as `tracking.mp4` (GIF if `ffmpeg` is missing).

## The error

`report.txt` gives each size-specific ejection velocity with its error budget (1 sigma):

* **statistical** - the spread of launch speeds within that size group, as a standard
  error of the mean (each particle's own measurement error is much smaller and part of it);
* **drag correction** - its uncertainty moves all particles together;
* **scale** - `--scale-err`, 5 % by default. If you measure the scale (e.g. a ruler in the
  tank), pass the uncertainty for the calibration you use.

They are added in quadrature into the **total**. The same uncertainty components are
computed separately for the small and large groups. The scale is the same for every video
filmed with the same setup, so for **comparing experiments** use the error without it
(also in the report). `ejection_velocity.csv` has the two headline values and the secondary all-size comparison
for each video. Existing `--append-to` files with the old header cannot be mixed with the
new size-specific schema; use a new file for appended results.
`--append-to all_experiments.csv` adds them as a row to one table for all experiments:

```bash
python3 eject_velocity.py exp1.tif --start 40 --end 160 --um-per-px 340 --append-to all_experiments.csv
python3 eject_velocity.py exp2.tif --start 40 --end 160 --um-per-px 340 --append-to all_experiments.csv
```

## Checking it: the simulator

`simulate.py` makes videos where the truth is known, runs the tracker and scores it.
The numerical results below validate the earlier all-size first-N benchmark; they do not
independently validate the new <1 mm and >2 mm cohort selection or its means.

```bash
# recommended: synthetic particles injected into a real video (everything else is real)
python3 simulate.py --inject smallSMG_L9_1_4.tif --start 40 --end 160
# real background with the real particles removed (all tracks can be judged)
python3 simulate.py --template smallSMG_L9_1_4.tif --start 40 --end 160
# strong air drag, a pause between the first fragments and the main ejection
python3 simulate.py --template video.tif --drag-length 3000 --main-wave 0.75 0.06
# test other tracker settings: anything after -- goes to eject_velocity.py
python3 simulate.py --inject video.tif -- --thresh 6
```

Results on `smallSMG_L9_1_4` (frames 40-160), first version → current:

| test | | first version | current |
|---|---|---|---|
| injection into the real video | particles found | 70 % | **91 %** |
| | first fragments found | 5 / 11 | **10 / 11** |
| | launch-speed error of one particle | - | **0.02-0.03 px/frame (~0.1 %)** |
| | ejection velocity (first 10) error | - | +2.5 % |
| real background, particles removed | tracks per particle (fragmentation) | 1.55 | **1.0** |
| | false tracks | 3 % | **0 %** |
| | ejection velocity (first 10) error | - | **-1.1 %** |
| noisier background | false tracks | - | 6-7 % |
| | ejection velocity (first 10) error | - | +1.8 % |
| strong air drag (drag length 3000 px) | drag length measured | - | 2994 px |
| | ejection velocity (first 10) error | - | -0.8 % |

And on the real video itself, the ejection velocity hardly depends on how much of it is
analysed: first 10 out = 181 ± 6 m/s (frames 40-160) and 178 ± 4 m/s (whole video),
medians 179 and 178 m/s (at 340 µm/px).

## If a video looks wrong

* Look at `track_gallery.png` and the viewer first.
* Null test above ~10 %: raise `--thresh` (e.g. 6) or `--min-len` (e.g. 6).
* Too few particles: lower `--thresh` (e.g. 4.5) or `--min-bg` (e.g. 0.02).
* Very large particles: `--scales 1 2 3`. The old (pre-November 2026) detection:
  `--noise global --scales 1 --min-bg 0.10 --black 0`.
* Want more or fewer particles in each size-specific ejection velocity: `--n-first 20`.
  The all-size first-N value remains a secondary comparison.
* Very slow particles (moving less than their own size per frame): `--bg-frames 0`.
