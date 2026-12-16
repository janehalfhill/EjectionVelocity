# Measuring the ejection velocity: what we did, how, and why

This document explains the method behind `eject_velocity.py` and `simulate.py`.
It is written for a mixed audience:

- **If you do not program**, read the plain-language parts and the maps. Skip the code
  boxes. You will still follow the whole argument.
- **If you know Python**, the code snippets show the exact lines where each idea lives.
  These excerpts come from the scripts, sometimes shortened (`...`).
- **If you know image analysis or tracking**, the boxes marked *For the experts* give
  the technical detail and the reasons behind the choices.

For how to *run* the scripts, see `README.md`.

> **How to view the maps.** The diagrams are written in [Mermaid](https://mermaid.js.org).
> GitHub shows them directly. In VS Code, open the Markdown preview
> (`Ctrl+Shift+V`). The *Markdown Preview Mermaid Support* extension
> (`bierner.markdown-mermaid`) is needed for this and is installed on this machine.
>
> **How to read the maps.** Every map reads from top to bottom. At the top is the
> question it answers. Each box below it is one main idea, with its details listed
> inside. Section numbers (like *→ 4.7*) point to where each idea is explained.

---

## Contents

0. [The whole method on one page](#0-the-whole-method-on-one-page)
1. [The experiment and the question](#1-the-experiment-and-the-question)
2. [A few words we will use](#2-a-few-words-we-will-use)
3. [Why this is hard](#3-why-this-is-hard)
4. [The pipeline, step by step](#4-the-pipeline-step-by-step)
5. [Why we simulated](#5-why-we-simulated)
6. [How we simulated](#6-how-we-simulated)
7. [How the method was developed](#7-how-the-method-was-developed)
8. [Why the numbers can be trusted](#8-why-the-numbers-can-be-trusted)
9. [Validation results](#9-validation-results)
10. [Known limits and what to check](#10-known-limits-and-what-to-check)

---

## 0. The whole method on one page


```mermaid
%%{init: {"flowchart": {"nodeSpacing": 20, "rankSpacing": 40}}}%%
flowchart TD
    R(["<b>The whole method</b>"])
    R --- N0["<b>What we want</b><br/><br/>• Speed of some of the first particles out<br/>• Approximate size of confidently tracked particles<br/>• Same rule every time<br/>• An honest error bar"]
    R --- N1["<b>What makes it hard</b><br/><br/>• Tiny, faint specks<br/>• Uneven background<br/>• Particles vanish and reappear<br/>• Launch origin hidden in autoclave"]
    R --- N2["<b>What we do</b><br/><br/>• Clean the image<br/>• Find the specks<br/>• Build tracks<br/>• Trace back to the core"]
    R --- N3["<b>How we check</b><br/><br/>• Simulations with known truth<br/>• Null test<br/>• Look at every track"]
    R --- N4["<b>What we get</b><br/><br/>• Ejection velocity in m/s<br/>• Particle size in half-Phi classes<br/>• Speed by size and launch time<br/>• Error budget"]
```

---

## 1. The experiment and the question

A Phantom high-speed camera films a tank lit from behind by LED panels
(MultiLED). When the core fragments, particles are ejected (file shows as particles ejecting out towards the right). Against the bright
panels, each particle is a small **dark speck**.

We report two headline ejection velocities: the mean launch speed of the first eligible
**small particles (<1 mm)** and the first eligible **large particles (>2 mm)** to leave
the core.

The analysis estimates apparent size for each confidently tracked particle. This size
estimate determines which of the two headline groups the particle can enter.

Before this work, this was done by hand in Fiji/TrackMate. Someone picked out particles from early frames and followed each one for 5-20 frames. That has four
problems:

| problem with hand tracking | what we wanted instead |
|---|---|
| slow (hours per video) | minutes per video |
| subjective (which particles exactly?) | the same rule every time |
| no error bar | a full error budget |
| hard to compare between experiments | a number per video, in one table |

```mermaid
flowchart LR
    A["Core<br/>fragments"] --> B["Particles fly<br/>past the LEDs"] --> C["Camera:<br/>10,000 frames/s"] --> D["TIFF stack<br/>+ .chd header"] --> E["eject_velocity.py"] --> F["Ejection velocity<br/>± error, m/s"]
```

---

## 2. A few words we will use

| word | meaning in plain language |
|---|---|
| **frame** | one picture of the video. At 10,000 frames/s, one frame lasts 0.1 ms |
| **px/frame** | how many pixels a particle moves between two pictures. This is the speed unit the script works in |
| **m/s** | the real speed. `m/s = px/frame × (µm per pixel) × 10⁻⁶ × frames per second` |
| **background** | what the image looks like without any particle |
| **noise** | the random flicker every camera pixel has, even when nothing changes |
| **σ (sigma)** | a measure of how big the noise is. "5 σ" means five times the typical flicker |
| **median** | the middle value of a list. Unlike the average, one extreme value does not move it |
| **track** | the list of positions of one particle over time |
| **launch** | the moment and place where the particle left the core |
| **absolute frame / video time** | a frame counted from frame 0 of the original video; seconds are frame ÷ frame rate |
| **Phi (Φ)** | the particle-size class used here: `log2(diameter in mm)`, rounded to the nearest 0.5 |
| **recall** | the share of the real particles that the script finds |
| **null test** | running the script on something that cannot exist, to see what it finds by pure chance |

A worked example of the unit conversion, with this setup:

```text
50 px/frame × 210 µm/px × 10⁻⁶ × 10,000 frames/s = 105 m/s
```

In the code, this is a single factor applied at the end:

```python
k_ms = fps * a.um_per_px * 1e-6 if a.um_per_px else None   # px/frame -> m/s
```

**Why work in px/frame and not m/s?** The video only knows pixels and frames. The
conversion depends on two numbers that come from outside the video: the frame rate and
the scale. Keeping them out until the very end means an error in either one changes
every result by the same factor and is easy to correct afterwards.

**Where those two numbers come from:**

- **Frame rate.** Read from the Phantom `.chd` header. The code reads the fields:

  ```python
  fr16 = struct.unpack_from("<H", d, off_setup)[0]
  fr32 = struct.unpack_from("<I", d, off_setup + 768)[0] if len(d) >= off_setup + 772 else 0
  info["fps"] = float(fr32 if 0 < fr32 < 10_000_000 else fr16)
  ```

- **Scale.** Not stored in the files. By default, the script detects the dark 27.7 mm source
  hole between its bright rims, fits its projected ellipse, and derives µm/px from the
  ellipse's major diameter. The fit also supplies the source x-coordinate (the hole center).
  `--um-per-px` and `--source-x` override those automatic values. Detection failure is
  reported rather than silently reverting to a guessed scale. The relative scale uncertainty
  is estimated from the fit with a 5 % minimum; `--scale-err` overrides it.

---

## 3. Why this is hard

Each box is one kind of difficulty. Each line inside names a difficulty and the section
that explains its fix.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 20, "rankSpacing": 40}}}%%
flowchart TD
    R(["<b>Why is it hard?</b>"])
    R --- N0["<b>The particles</b><br/><br/>• Faint, a few pixels → 4.3, 4.4<br/>• Blurred streaks → 4.4<br/>• Fast: 2-3 frames per panel → 4.9"]
    R --- N1["<b>The background</b><br/><br/>• LED panels and dirt → 4.1<br/>• Dim plume areas → 4.3"]
    R --- N2["<b>Visibility</b><br/><br/>• Hidden in dark gaps → 4.2<br/>• One particle in pieces → 4.7"]
    R --- N3["<b>The crowd</b><br/><br/>• Random specks line up → 4.8, 4.10"]
    R --- N4["<b>The geometry</b><br/><br/>• Launch never seen → 4.11<br/>• Drag slows particles → 4.11"]
```

In words:

- **The particles** are a few pixels wide and often only slightly darker than the
  background. Large ones are smeared into streaks by their motion. The fastest cross an
  LED panel in 2-3 frames.
- **The background** has bright LED panels with dark gaps, dirt on the window, and in
  some videos a dense moving vapour plume.
- **Visibility.** Particles are invisible in the gaps and inside the plume, so one
  particle shows up as several separate pieces.
- **The crowd.** Dense videos have hundreds of specks per frame. By chance, some of them
  line up and look like a track.
- **The geometry.** The launch itself is never filmed. Each particle must be traced back
  to the core, and drag slows it on the way.

---

## 4. The pipeline, step by step

This is the full path from video to number, in five stages. Each box is a subsection
below. Read the stages from top to bottom, and the boxes inside each stage from left to
right.

```mermaid
flowchart TD
    subgraph S1["Stage 1 · Clean the image"]
        direction LR
        A1["4.1 Remove the<br/>still background"] --> A2["4.2 Keep only<br/>lit areas"] --> A3["4.3 Measure noise<br/>per brightness"]
    end
    subgraph S2["Stage 2 · Find the specks"]
        direction LR
        B1["4.4 Detect<br/>dark specks"] --> B2["4.5 Learn direction<br/>and speed"]
    end
    subgraph S3["Stage 3 · Build tracks"]
        direction LR
        C1["4.6 Link frame<br/>to frame"] --> C2["4.7 Join<br/>pieces"] --> C3["4.8 Check<br/>each track"] --> C4["4.9 Search for<br/>fast particles"]
    end
    subgraph S4["Stage 4 · Reject chance"]
        direction LR
        D1["4.10 Null test"] --> D2["4.10 Chance test"]
    end
    subgraph S5["Stage 5 · Measure"]
        direction LR
        E1["4.11 Drag and<br/>trace back"] --> E2["4.12 Size-specific<br/>headlines and errors"] --> E3["4.13 Refine size<br/>and compare by size/time"]
    end
    S1 --> S2 --> S3 --> S4 --> S5
```

The function that runs this whole chain is `analyze()` in `eject_velocity.py`.

---

### 4.1 Remove the static background

**Problem.** The LED panels, the gaps between them and the dirt on the window are all
much more visible than the particles. If we search the raw image for dark spots, we find
the gaps and the dirt.

**Idea.** Those things **do not move**, while particles move more than their own size
from one frame to the next. So for each pixel we look at the same pixel in the 7
neighbouring frames and take the **median**. A particle passes through a pixel for only
one or two of those 7 frames, so the median ignores it. The median is "the pixel without
the particle". Subtracting gives only what moves.

We then express each pixel as **darkness**: the fraction of light it lost compared with
its background. A particle that blocks 30 % of the light has darkness 0.3, whether it
sits on a bright or a dim part of the panel.

```python
def contrast(frames, bg_sigma, bg_frames, full_scale, black=0.0):
    f = frames.astype(np.float32) - np.float32(black)
    if bg_frames and bg_frames > 1:
        B = ndi.median_filter(f, size=(bg_frames, 1, 1), mode="nearest")   # median over time only
    ...
    return (B - f) / (np.maximum(B, 0) + eps), smooth                      # darkness = light lost / background
```

The `size=(bg_frames, 1, 1)` is the key: the window spans 7 frames in **time** and only 1
pixel in **space**. We remove things that stay still, not things that are big.

> **For the experts.** A spatial high-pass filter (subtract a blurred version) was the
> first approach. It leaves ringing at LED edges and cannot remove dirt that is the same
> size as a particle. The temporal median removes both exactly. Its one limit: a particle
> slower than about its own diameter per frame would be partly absorbed into the
> background (`--bg-frames 0` switches back to the spatial method for such videos). The
> black level is subtracted first. It is measured from the video as the 0.1st percentile,
> so "light lost" is measured from true zero.

---

### 4.2 Keep only lit areas

**Problem.** A dark particle in front of a dark gap is invisible. Searching there only
finds noise.

**Idea.** We search only where the background is bright enough for a particle to show.
We also save this "lit map" for every frame. Later steps use it to tell
*"the particle is missing here because it was hidden"* apart from
*"the particle is missing here although it should have been seen"*.

```python
lit = bg[i] > lit_level                          # enough backlight to see a speck
...
lits.append(lit[::LIT_STEP, ::LIT_STEP].copy())  # stored at 1/4 resolution for later checks
```

---

### 4.3 Measure the noise per brightness level

**Problem.** To decide whether a dark spot is real, we compare it to the noise. But
camera noise **depends on brightness**: bright pixels flicker more than dim ones in
absolute terms. One noise value for the whole image means:

- in dim areas (inside a plume) the threshold is too low, so noise looks like particles;
- on bright LEDs the threshold is too high, so real particles are lost.

**Idea.** We sort pixels into 8 groups by background brightness and measure the noise in
each group separately. A "5 σ" detection then means the same thing everywhere in the
image.

```python
def noise_by_level(v, bg, lit, nbins=8, step=3):
    """Median and robust (MAD) noise of v as a function of the background level bg."""
    ...
    edges = np.unique(np.quantile(b, np.linspace(0, 1, nbins + 1)))   # 8 brightness groups
    for k in range(len(edges) - 1):
        sel = idx == k
        ...
        sigs.append(1.4826 * np.median(np.abs(x[sel] - m)))         # robust noise of this group
    ...
    return np.interp(bg, cen, meds), np.interp(bg, cen, sigs)       # one noise value per pixel
```

> **For the experts.** The noise estimate is the MAD (median absolute deviation) ×
> 1.4826, which equals the standard deviation for Gaussian noise but is not inflated by
> the particles themselves. Groups are quantile-based, so each holds the same number of
> pixels. This change is what made dark, plume-filled videos (L9_7) work with the same
> settings as bright ones.

---

### 4.4 Detect dark specks

**Problem.** We need to find small, round, dark blobs and nothing else: not the
elongated edges of LEDs or of the plume, and not one particle split into three pieces.

**Idea, in three parts:**

1. **A blob filter.** The Laplacian of Gaussian (LoG) is a standard filter that responds
   strongly to round blobs of a chosen size. Each response is divided by the noise from
   4.3, so it becomes "how many σ above noise". We keep peaks above **5 σ** (strong) and
   remember peaks above **3.5 σ** (weak) for later.
2. **A roundness test.** For each peak we measure the curvature in two directions. A
   round speck curves the same in both directions. An edge curves in only one. We reject
   anything too elongated.
3. **Two coarse detection scales.** The default full-frame search uses scales 1 and 2.
   Some larger or motion-blurred particles fragment at the smaller scale; the second
   scale helps the tracker find them. These are detection scales, not the final particle
   size classes. Overlapping detections are reduced to one detection per speck.

```python
for sc in scales:                                   # default sizes: 1x and 2x
    ...
    l1, l2 = tr + rt, tr - rt                       # curvature along the two main directions
    roundish = (l2 > 0) & (l2 >= (blob_ratio if sc == scales[0] else big_ratio) * l1)
    log = -ndi.gaussian_laplace(img, sg) * sg ** 2  # blob filter
    med, sig = noise_by_level(log, bg, lit)
    z = (log - med) / sig                           # in units of noise
    peaks = (z == ndi.maximum_filter(z, size=2 * ms + 1)) & (z > thresh_k) & lit & roundish
```

Each detection gets a **sub-pixel position** (a weighted centre of its neighborhood).
This matters: speeds come from differences in position, and a 0.1 px error per point
becomes a speed error.

> **For the experts.** Roundness uses the eigenvalues of the Hessian of the smoothed
> image. The ratio `l2/l1 ≥ 0.3` at the small size and `≥ 0.15` at the large size (which
> accepts motion-blurred streaks). The LoG is scale-normalised (`× σ²`) so responses at
> both sizes are comparable. Overlapping detections at different sizes are resolved
> greedily by score. Keeping this broad search small avoids the high cost of searching
> many scales over every pixel in every frame; accepted tracks are sized separately in
> local image patches (4.13).

---

### 4.5 Learn direction and speed from the data

**Problem.** The tracker needs to know roughly which way particles go and how fast. We
did not want to type these in by hand for each video. A wrong guess would bias the result.

**Idea.** We look for any three strong specks in three consecutive frames that sit on a
straight line at equal spacing. Those "triplets" are almost always real particles. Their
histogram gives the main direction and the range of speeds.

We also count triplets going the **opposite** way. No particles fly back into the core,
so those triplets are pure chance. Subtracting them removes the chance level from the
speed estimate. This is the first appearance of an idea we use again and again: **the
impossible direction measures chance** (see 4.10).

```python
cone = angle_diff(ang, peak) <= 30            # triplets in the main direction
opp = angle_diff(ang, peak + 180) <= 30       # triplets the opposite way = chance
...
net = np.clip(np.histogram(sp[cone], bins)[0] - np.histogram(sp[opp], bins)[0], 0, None)
```

---

### 4.6 Link specks frame to frame

**Problem.** In each frame we have a cloud of specks. We need to decide which speck in
frame *n+1* is the same particle as which speck in frame *n*.

**Idea.**

1. **Predict.** Each existing track predicts where its particle will be next, from its
   recent speed (and, for long tracks, its slowing down).
2. **Look ahead.** A new track is cheaper to start if frames *n+1* and *n+2* also have
   specks on the same line. This favors real particles over chance pairs.
3. **Match optimally.** When several tracks compete for several specks, we choose the
   assignment with the lowest total error for the whole group, not greedily one at a time.
   This is the Hungarian algorithm.
4. **Strong to start, weak to continue.** A track can only *start* on a strong (5 σ)
   detection. Once it exists, it may continue through weak (3.5 σ) ones. A faint particle
   is still followed, but faint noise cannot start a track.

```python
pred = last[:, 1:3] + vel * dt[:, None] + 0.5 * acc * (dt ** 2)[:, None]   # predicted position
...
pairs = match_sparse(R, C, W)            # globally optimal matching, per group of competitors
...
if j not in used_d and det[j, 2] >= strong:   # only strong detections start a new track
    active.append({"pts": [(f, y, x, s)], "vel": None, ...})
```

> **For the experts.** `match_sparse` splits the cost graph into connected components
> and runs `scipy.optimize.linear_sum_assignment` on each one, so the cost stays small
> in dense frames. New-track costs are biased upward (`3.2 × max_pred_err`) so that an
> established track always wins a contested speck.

---

### 4.7 Join broken pieces across gaps

**Problem.** A particle disappears in every dark gap between panels and reappears on the
next panel. The tracker sees two (or more) separate short tracks. Early tests showed
**1.55 tracks per particle**. Every extra piece is counted as an extra particle and has a
shorter, less precise speed.

**Idea.** For the end of each piece, predict where the particle would reappear. A later
piece is joined if **all** of these hold:

- it starts where the prediction says,
- it has the same velocity,
- the combined track is still one smooth line,
- the frames where the particle was missing are frames where it **could not be seen**
  (in a dark area, checked with the lit map from 4.2). At most 2 missed frames in the
  light are allowed.

```python
dv = np.hypot(avx - B["vx"], avy - B["vy"])          # velocity mismatch
if dv > dv_tol:
    continue
miss = 0
for fm in range(fe + 1, fs):                         # frames in the gap
    ...
    if ... lits[fm][int(ym) // LIT_STEP, int(xm) // LIT_STEP]:
        miss += 1                                    # it was in the light and still not seen
if miss > a.max_lit_miss:
    continue
```

After this step, fragmentation dropped to about **1.0 track per particle**.

---

### 4.8 Check every track

**Problem.** Some "tracks" are not particles: LED edges, chance alignments of noise, two
particles accidentally joined.

**Idea, three tests:**

1. **Long and straight enough.** At least 5 points, at least 3 of them strong, and the
   positions within 0.6 px (RMS) of a smooth path. "Smooth" allows a straight line, a
   line slowed by air drag, or a gentle deceleration. This lets slowing particles pass
   without letting zig-zags through.
2. **Speed and direction** inside the range learned in 4.5.
3. **Continuation test.** A real particle's track ends because the particle leaves the
   light (into a gap, the plume, or out of the image). A chance alignment ends in the
   middle of a bright area, with nothing where the next point should be. We extend each
   track 6 frames forward and backward. If it is in the light at least 4 times and is
   missing at least 80 % of those times, it is rejected.

```python
def continues_ok(tr, fit, trees, lits, shape, a, kpre=0.0, K=6, kappa_max=1 / 5000):
    """Reject tracks that end in the middle of a lit area with nothing to follow (chance alignments)."""
    ...
    for k in range(1, K + 1):
        for f in (int(tr[-1, 0]) + k, int(tr[0, 0]) - k):   # after the end and before the start
            ...
            if ... not lits[f][...]:
                continue                                      # in the dark: no information
            lit += 1
            ...
            miss += not found
    return not (lit >= a.cont_min_lit and miss >= a.cont_frac * lit)
```

---

### 4.9 Search for fast particles separately

**Problem.** The fastest particles (above about 55 px/frame) cross one LED panel in only
2-3 frames, then vanish in a gap. The frame-to-frame tracker needs about 3 consecutive
detections to start, so it misses many of them. These are exactly the **first particles
out**, the ones the headline depends on. Missing them made the first tracker's ejection
velocity **about 36 % too low**.

**Idea.** Use every fast pair of strong detections as the seed of a straight line. Look
along that line, forward and backward, for detections in other frames. Keep the line
only if:

- the hits come in **runs** of consecutive frames (2-3 per panel), as a real fast
  particle produces, not scattered at random;
- the number of hits is far more than **chance** would give at the local density of
  specks. We compute this probability exactly (a Poisson tail) and require it to be below
  1 in 100,000.

```python
# need runs of consecutive frames (2-3 per LED panel), not scattered hits
runs = np.diff(np.flatnonzero(np.diff(np.r_[-10, fr, 10 ** 9]) != 1))
if not ((runs >= 2).sum() >= 2 or runs.max() >= 4):
    continue
...
m = len(tr) - 2                            # hits beyond the seed pair
if poisson_tail(m, lam) > a.fast_p:        # could chance have done this? (fast_p = 1e-5)
    continue
```

**Speed matters too.** The first version of this search took more than 45 minutes per
video. A quick pre-screen now checks every seed against a cheap chance estimate first.
Only the promising seeds get the full check. This brought it down to about 10 minutes.

---

### 4.10 The null test and the chance test

This is the most important idea for trusting the result. The diagram shows how the two
tests work together: the null test (bottom row) sets the bar that every real track (top
row) must pass.

```mermaid
flowchart LR
    V["Same video,<br/>same settings"]
    V --> F["Track in the<br/>real direction"] --> T["Candidate<br/>tracks"] --> S["Chance score<br/>of each track"]
    V --> N["Track in the<br/>opposite direction"] --> NC["Chance tracks<br/>nothing real goes this way"] --> BAR["The bar: rarer than<br/>95% of chance tracks"]
    S --> Q{"Passes<br/>the bar?"}
    BAR --> Q
    Q -- yes --> K["Counted"]
    Q -- no --> X["Listed, but left<br/>out of the averages"]
```

**The null test.** We rerun the entire tracker, with exactly the same settings, but ask
for particles moving **opposite** to the real flow (back into the core). Nothing moves
that way. So whatever it finds is what chance produces **in this particular video**, with
its own density, noise and plume. This is a built-in control experiment.

```python
nk = run((direction + 180) % 360, "null test: ")[0]   # same tracker, impossible direction
```

**The chance test.** For each track, we ask: at the density of specks around each of its
points, how likely is it that a random speck would land that close to the predicted
position? We multiply these probabilities over the points (in logarithms, so they add).
The null-test tracks show how "unlikely" chance tracks can look in this video. A real
track must be **less likely than 95 % of them**.

```python
def chance_score(tr, trees, tol, R=25.0):
    """log10 of the chance that random specks (at the local density) give the track's points after the first two."""
    s = 0.0
    for q in tr[2:]:
        n = len(t.query_ball_point(q[1:3], R)) - 1        # specks within 25 px
        s += np.log10(max(-np.expm1(-n * (tol / R) ** 2), 1e-6))   # P(a random one lands within tol)
    return s

# the bar is set from this video's own null-test tracks
chance_cut = min(float(ns[len(ns) // 20]), -2.0)       # beat ~95% of them
```

**Why this was needed.** In a very dense video (L9_2a), random specks lined up into
slow, short "tracks" far from the core. Traced back, a slow track far away gives a launch
time *long before* the real ejection, so it landed in the "first 10". The headline came
out at 66 m/s. With the chance test it is about 126 m/s, and the first tracks are real
fast particles.

---

### 4.11 Air drag and tracing back to the core

**Problem.** We never see the launch. We see each particle partway along its path. Air
drag slows it on the way, so the speed we measure is lower than the launch speed.

**Idea.**

1. **Measure the drag** from the data: long tracks of fast particles show a slight
   deceleration. With a quadratic drag law the deceleration is proportional to speed²,
   so each track gives one estimate of the drag constant κ. We combine them, weighted by
   their precision. We use only fast particles (≥ 60 % of the speed of the first ones out),
   because small, slow, late particles slow down much more and are not what we measure.
2. **Trace back.** For each track, compute the distance *s* back to the source line along
   its direction. With quadratic drag, speed falls exponentially with distance, so:

   ```text
   launch speed  v₀ = v₁ · e^(κ·s)
   ```

   where *v₁* is the speed at the first point we saw. The same formula gives the launch
   time and the launch height.

```python
def launch(fit, first_frame, source_x, kappa, kappa_se):
    """Extrapolate a track back to the source line: launch frame, launch speed and its error."""
    ...
    s = (x1 - source_x) / (vx / v)          # path length back to the source
    kap = max(kappa, 0.0)                   # drag can only slow particles down
    v1 = v * np.exp(kap * v * (fit["tref"] - first_frame))   # speed at the first point
    v0 = v1 * np.exp(kap * s)               # speed at launch
    tau = s / v1 if kap * s < 1e-6 else (1 - np.exp(-kap * s)) / (kap * v1)   # time since launch
```

The order matters, and the code follows it:

```mermaid
flowchart LR
    A["Trace back,<br/>no drag"] --> B["Pick the fast,<br/>early particles"] --> C["Measure<br/>drag κ"] --> D["Trace back,<br/>with drag"] --> E["Merge pieces of<br/>one particle"] --> F["Final launch<br/>order"]
```

1. A first trace-back without drag gives a rough launch order.
2. From that, we pick the fast, early particles.
3. Their long tracks give the drag constant κ.
4. Every track is traced back again, now with drag.
5. Pieces with the same launch time, height and speed are merged into one particle.
6. The final launch order and the exclusions (below) are decided.

> **For the experts.** Quadratic drag: `dv/dt = −κ v²`, equivalently `dv/ds = −κ v`,
> so `v(s) = v₀ e^(−κ s)` and `s(t) = (1/κ) ln(1 + κ v₀ t)`. The simulator uses exactly
> this law with a drag length `L = 1/κ`. κ is the precision-weighted mean of per-track
> `−a/v²`. Its error is inflated by √χ² when the tracks disagree more than their errors
> allow. If κ is not positive, no correction is applied (drag cannot speed particles up).

**Exclusions.** A track stays in the lists (you can see it in the viewer) but is left
out of the averages if:

| reason shown | what it means |
|---|---|
| speed unlike neighbours | launched at the same time as ~10 others but with a very different speed (more than 4 robust σ away) |
| weak track | only 5 points and fewer than 4 strong ones |
| could be chance | fails the chance test (4.10) |
| isolated launch | no other particle launched within 10 frames; a lone "particle" long before the ejection is almost always noise |
| not from the core | traced back, it reaches the source line at a height no long track comes from |

---

### 4.12 Size-specific headlines and their errors

**Which numbers?** The official results are separate mean launch speeds for:

- **small:** diameter strictly below 1 mm;
- **large:** diameter strictly above 2 mm.

For each group, eligible tracks are ordered by launch time and the first up to
`--n-first` are averaged (10 by default). The count applies independently to each group.
Only accepted tracks with a stable size estimate can enter either group. Particles from
1 mm through 2 mm inclusive, and particles with unavailable or unstable size estimates,
are excluded from these two headline means. They remain in the all-particle diagnostics.

The previous all-size first-N mean is retained as a **secondary comparison**. It is not
one of the two official headline values and can include middle-band and unsized tracks.
The all-particle averages and launch-time/Phi bins also remain unchanged.

Alongside those full analysis-window headlines, the report gives **first-wave-bounded means** for
the same two size classes. The boundary is the latest extrapolated launch frame among
the tracks marked as the fast first wave. Each supplemental mean includes all accepted,
stably sized particles in that class launched on or before that boundary, not only the
fast tracks used to locate it. A class with no eligible particles in the window is reported
as unavailable. This diagnostic leaves tracking and the existing headlines unchanged.

The app processes frames 0-799 by default (`--end 800`, exclusive). This is a conservative
processing limit, not a velocity-selection window; use `--end` to change it or
`--full-video` to process the entire recording.

For a like-for-like workflow check, `--colleague-windows` accepts a CSV with
`experiment_id,start_seconds,end_seconds`. The app expands each colleague observation
interval to 1.5 times its original duration, centered on the same midpoint, then includes
an accepted app track if it has at least one observed point inside that expanded interval.
The comparison is separate from the first-N and first-wave results and uses observed
frames, not extrapolated launch times. Experiments without a source interval have no
colleague-window comparison.

```python
headline_by_size = {
    band: first_n_by_launch_time(
        track for track in accepted_tracks if track.size_band == band
    )
    for band in ("small", "large")
}
first_wave_by_size = {
    band: accepted_tracks_in_size_class_launched_by(first_wave_end)
    for band in ("small", "large")
}
colleague_window_by_size = {
    band: accepted_tracks_with_observations_in(expanded_window)
    for band in ("small", "large")
}
```

Separating the size cohorts avoids letting a change in the relative number of small and
large particles change either headline mean. The all-particle average is still reported
for diagnostics, but it is sensitive to how much of the slow late cloud is analysed.

**The error budget.** Three separate parts, because they behave differently:

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 20, "rankSpacing": 40}}}%%
flowchart TD
    R(["<b>Error budget</b>"])
    R --- N0["<b>Statistical</b><br/><br/>• Spread within each size group<br/>• Shrinks with more particles"]
    R --- N1["<b>Drag correction</b><br/><br/>• Uncertainty of the drag constant<br/>• Shifts all particles together"]
    R --- N2["<b>Scale</b><br/><br/>• 210 µm/px by default, or supplied calibration<br/>• Shared calibration uncertainty cancels between matching experiments"]
```

- **Statistical:** the spread of the selected group's launch speeds, as a standard error
  of the mean.
  It gets smaller with more particles.
- **Drag correction:** the uncertainty of the drag constant. It moves all particles up or
  down together, so it does **not** get smaller with more particles.
- **Scale:** the selected spatial calibration, automatically estimated from the known
  27.7 mm source-hole diameter by default or supplied with `--um-per-px`. The relative
  uncertainty is estimated from the automatic fit (5 % minimum) or set with
  `--scale-err`. It is shared by measurements using the same setup, so that component
  cancels when those experiments are compared.

```python
stat = sd / np.sqrt(n)                                               # statistical (SEM)
drag = float(np.nanmean(v * path) * d["kappa_se"])                   # drag, shared by all particles
scale = b["mean"] * k_ms * a.scale_err                               # scale, shared by all videos
total_ms = float(np.hypot(rel * k_ms, scale))                        # added in quadrature
```

The report gives two results:

- **total error**: use this when quoting the absolute speed;
- **same-setup error** (without the scale): use this when comparing two experiments
  filmed with the same camera position and zoom, because the scale error is identical
  for both and cancels.

---

### 4.13 Refine particle size and compare velocity by size and time

The full-frame detector is deliberately kept to two coarse scales (1 and 2 by default).
Searching many scales over every pixel in every frame would be much slower. Instead,
after tracking and exclusion checks, each accepted track is refined in a small patch
around up to five of its strong detections.

For each sampled detection, the method estimates a local background and noise from an
annulus, searches a range of LoG scales in that patch, and measures the particle's
intensity-weighted width perpendicular to its fitted direction of motion. Measuring
across the path reduces the apparent widening caused by motion blur along the path. At
least three sampled measurements must succeed and their spread must be stable; otherwise
the track has no size estimate. This refinement is for non-excluded tracks only.

The estimated width is converted to an apparent Gaussian full width at half maximum
(FWHM), then to millimetres using the selected spatial calibration. The script uses the
following sign convention:

```text
diameter_mm = FWHM_px × 2√(2 ln 2) × µm_per_px / 1000
Phi = log2(diameter_mm), rounded to the nearest 0.5

0 Phi  = 1 mm
+1 Phi = 2 mm
-1 Phi = 0.5 mm
```

Thus larger diameters have larger Phi values in this project. The calibration is
essential: without a valid `--um-per-px` value, Phi cannot be reported, though the
pixel-width estimate may still exist. Particle diameter is approximate because particles
are imaged as blurred dark spots, and confidence is determined by consistency across
sampled detections rather than a separate calibrated uncertainty interval.

The headline groups use the continuous diameter estimate, not rounded Phi: `<1 mm` is
small, `>2 mm` is large, and the closed interval `[1 mm, 2 mm]` is middle-band. Exact
1 mm and 2 mm estimates therefore belong to neither headline group. An unavailable or
unstable estimate also cannot enter either group. These exclusions apply only to the
two size-specific headline means; the secondary all-size reference and all-particle
diagnostics retain their existing inclusion rules.

The dashboard always shows the mean Phi of accepted tracks with stable size estimates.
Clicking a track shows its individual Phi when available, or indicates that the size is
uncertain or uncalibrated. The selected-particle card also shows its launch frame and
the interval over which it was observed. These absolute frames are measured from video
frame 0; displayed times in seconds are frame divided by the video's frame rate. The
analysis start frame is added back, so choosing a later analysis window does not reset
the displayed video time.

`summary.csv` includes the refined pixel width, apparent diameter in mm, size band, Phi,
and membership flags for the two headline groups, the first-wave-bounded cohorts, the
optional colleague-window cohorts, and the secondary all-size group. The first-wave
boundary and any source/expanded colleague windows are recorded in `ejection_velocity.csv`;
`size_velocity_by_time.csv` and the matching report table group non-excluded, sized
tracks by half-Phi class and launch-time intervals. They include the count, median launch
speed, and fastest corrected launch speed in each bin. `launch_history.png` colors
accepted tracks with stable Phi estimates by size and distinguishes tracks that are
excluded or lack a size estimate. These bins summarize the tracked sample; they are not
a complete particle-size distribution and can be empty for a size class or time interval.

---

## 5. Why we simulated

The simulation results in this section were collected for the earlier all-size first-N
headline. They validate tracking, speed estimation, and that secondary benchmark; they
do not independently validate the newer <1 mm and >2 mm cohort selection or its means.
The size-specific headlines use the refined size measurements described in 4.13.

**The core problem: on a real video we never know the right answer.** If the script says
189 m/s, is that right? Or is it missing the fastest particles? Or counting noise? You
cannot tell from the real video alone. Comparing with hand tracking does not settle it
either: hand tracking has its own biases and no error bar.

So we built videos **where the truth is known exactly**, ran the script on them, and
compared.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 20, "rankSpacing": 40}}}%%
flowchart TD
    R(["<b>Why simulate?</b>"])
    R --- N0["<b>The problem</b><br/><br/>• Real videos have no answer key<br/>• Hand tracking is no reference"]
    R --- N1["<b>The answer key</b><br/><br/>• Every true launch is known<br/>• Every true position is known"]
    R --- N2["<b>What it measures</b><br/><br/>• Particles found<br/>• Pieces per particle<br/>• Invented tracks<br/>• Speed error"]
    R --- N3["<b>What it caught</b><br/><br/>• First tracker 36 % too low<br/>• 1.55 pieces per particle"]
```

**What the simulation found that nothing else would have.** The first tracker gave a
plausible-looking number on real videos. Only the simulation showed that it:

- split particles into pieces (1.55 tracks per particle),
- invented tracks along LED edges,
- missed fast particles, which made the ejection velocity **about 36 % too low**.

That last one is the important lesson: **a 36 % bias looked completely normal** on the
real video. Without a known answer, we would have published it.

---

## 6. How we simulated

`simulate.py` has three modes. They answer different questions.

```mermaid
flowchart LR
    subgraph M["Build a test video"]
        direction TB
        I["Injection<br/>real video + fake particles"]
        T["Template<br/>real particles removed<br/>+ fake particles"]
        P["Stress test<br/>drawn background<br/>+ fake particles"]
    end
    M --> R["Run the tracker<br/>as on real data"] --> S["Compare with<br/>the truth"] --> C["Scores"]
```

"Fake particles" here means synthetic particles whose every parameter we chose, so we
know the right answer for each one.

| mode | background | what it tests best | limit |
|---|---|---|---|
| **injection** | the real video, untouched | everything under real conditions: real LEDs, real noise, real plume, real other particles | real particles are still there, so a track that is not an injected one cannot be called "false" |
| **template** | real video with the real particles removed | false tracks: every track found must be an injected particle | the noise is modelled, not real |
| **procedural / stress** | drawn from scratch | extreme cases: strong drag, a pause between the first fragments and the main ejection, noisier backgrounds | less realistic |

### 6.1 Making realistic particles

The particles are not random dots. Their parameters copy the real experiment: a small
early group of fast fragments, then a main ejection whose particles get slower the later
they leave. Each particle has its own size, contrast and direction.

```python
def make_particles(rng, n, n_frames, source_x, H, drag_length, main=(0.62, 0.12), early_speed=(38, 52)):
    """Launch parameters resembling the real experiment (frames relative to the clip start)."""
    for i in range(n):
        early = rng.random() < 0.15
        if early:  # early fragments: 15 %, fast
            t0 = rng.uniform(0.1, 0.3) * n_frames
            v0 = rng.uniform(*early_speed)
        else:      # main ejection: later ones are slower
            t0 = rng.normal(main[0], main[1]) * n_frames
            v0 = float(np.clip(48 - 28 * (t0 / n_frames - 0.3) + rng.normal(0, 5), 10, 60))
        ...
        P.append(dict(..., sigma=rng.uniform(0.7, 1.8), contrast=rng.uniform(0.12, 0.6)))
```

Each particle then moves with **the same quadratic drag law** the tracker assumes
(section 4.11):

```python
s = p["v0"] * tau if np.isinf(p["L"]) else p["L"] * np.log1p(p["v0"] * tau / p["L"])
```

### 6.2 Drawing them into the video

Each particle is drawn as a soft dark spot that **removes a fraction of the light**
behind it, as a real particle does in backlighting. On a dark gap it removes almost
nothing, so it is invisible there, exactly like a real particle.

```python
blk = p["contrast"] * np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * p["sigma"] ** 2))
video[t, y0:y1, x0:x1] *= 1 - blk          # multiply: block a fraction of the backlight
```

For each particle and frame, the simulator also records whether a human could have seen
it there (enough backlight and contrast above 3× the noise). A particle that was never
visible for at least 3 frames is not counted against the tracker. We only ask it to find
what is findable.

In template mode, noise is added with the model **measured from the real video**
(variance = a + b × brightness), so the simulated noise behaves like the camera's.

### 6.3 Scoring

The scorer matches every reported track to the true particles, point by point (within
2.5 px). A track counts as correct if at least 80 % of its points belong to one particle.

| question | measured as |
|---|---|
| does it find the particles? | **recall**: % of trackable particles found |
| does it split particles into pieces? | **tracks per particle** |
| does it invent particles? | **false tracks** (template mode) |
| is each speed right? | **launch-speed error** per particle, its bias and spread |
| is the earlier all-size reference right? | **ejection-velocity error**: mean of the first 10 found vs mean of the true first 10 |

```python
est = np.mean([float(r["launch_speed_px_per_frame"]) for r in rows[:nn]])   # earlier all-size reference
tru = np.mean([Pd[pid]["v0"] for pid in tr_sorted[:nn]])                    # true all-size first 10
lines.append(f"  first {nn:2d} launched    : estimated {est:6.2f}  true {tru:6.2f}  "
             f"error {est - tru:+.2f} ({100 * (est - tru) / tru:+.1f}%)")
```

> **For the experts.** The tracker is run as a separate process with the same command
> line as on real data (`--no-viewer --no-plots`), so the test exercises exactly the code
> path used in production, not a special test mode. Anything after `--` on the
> `simulate.py` command line is passed to the tracker, so any setting can be tested
> against the truth.

---

## 7. How the method was developed

Every change followed the same loop: change the script, measure it on simulations with
known truth, check it on the real videos, and keep it only if it helped.

```mermaid
flowchart LR
    A["Change<br/>the script"] --> B["Test on<br/>simulations"] --> C{"Scores better<br/>or equal?"}
    C -- yes --> D["Test on<br/>real videos"] --> E{"Tracks<br/>look right?"}
    E -- yes --> F["Keep it"]
    C -- no --> X["Drop it"]
    E -- no --> X
```

The path, in order:

```mermaid
flowchart TD
    subgraph P1["Build a tracker that is right"]
        direction LR
        S1["1 · Read<br/>the files"] --> S2["2 · First<br/>tracker"] --> S3["3 · Fix its<br/>biases"] --> S4["4 · Make it<br/>faster"]
    end
    subgraph P2["Make the result robust and universal"]
        direction LR
        S5["5 · Define the<br/>headline"] --> S6["6 · Error<br/>budget"] --> S7["7 · Dark, plume<br/>videos"] --> S8["8 · Dense<br/>videos"]
    end
    P1 --> P2
```

1. **Read the files.** Frame rate from the `.chd` header, after fixing a bug in the
   header offset. The current script defaults to 210 µm/px; the calibration can be
   supplied for each video.
2. **First tracker.** It worked, but the simulator showed three biases (table below).
3. **Fix its biases.** Temporal background, roundness test, gap closing, continuation
   test and the fast-particle line search.
4. **Make it faster.** The fast search went from more than 45 minutes per video to about
   10 minutes.
5. **Define a stable reference.** The earlier all-size first 10, because it hardly
   depends on the frame range analysed.
6. **Error budget.** Statistical, drag and scale errors kept separate.
7. **Dark, plume videos** (L9_7, November 2026). Noise per brightness and two detection
   sizes.
8. **Dense videos** (L9_2a). The chance test, calibrated by the null test.

Which bias each fix addressed:

| bias seen in simulation | fix | section |
|---|---|---|
| false tracks along LED edges | temporal background + roundness test | 4.1, 4.4 |
| 1.55 tracks per particle | gap closing using the lit map | 4.7 |
| chance alignments in lit areas | continuation test | 4.8 |
| fast particles missed (−36 %) | fast-particle line search | 4.9 |
| fake slow tracks in the first 10 | chance test calibrated by the null test | 4.10 |
| dark videos: noise mistaken for particles | noise per brightness | 4.3 |
| big or blurred particles in pieces | two detection sizes | 4.4 |

---

## 8. Why the numbers can be trusted

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 20, "rankSpacing": 40}}}%%
flowchart TD
    R(["<b>Why it works</b>"])
    R --- N0["<b>Clean by time</b><br/><br/>• Still things vanish → 4.1<br/>• Moving particles stay"]
    R --- N1["<b>Fair thresholds</b><br/><br/>• Noise per brightness → 4.3"]
    R --- N2["<b>Self-calibrating</b><br/><br/>• Everything measured from the video<br/>• Nothing tuned by hand"]
    R --- N3["<b>Built-in controls</b><br/><br/>• Null test → 4.10<br/>• Known-truth simulations → 5, 6"]
    R --- N4["<b>Robust result</b><br/><br/>• Two size-specific means → 4.12<br/>• Errors kept separate → 4.12"]
```

The single most important point: **nothing is tuned by hand to a particular video.** The
black level, the noise at each brightness, the direction, the speed range, the drag and
the chance threshold are all measured from the video being analysed. That is why the same
settings work on a bright video (L9_1_4), a dark one with a dense plume (L9_7) and a very
dense one (L9_2a).

---

## 9. Validation results

**On simulations** (injection into L9_1_4, frames 40-160):

| measure | result |
|---|---|
| ejection-velocity error (first 10) | about **+1 %** (+0.9 %; was +2.5 % with the earlier detection) |
| single-particle launch-speed error | about **0.04 px/frame** |
| recall (trackable particles found) | about **86 %** |
| fragmentation | **1.02** tracks per particle |

**On real videos:**

| video / test | ejection velocity (first 10) | note |
|---|---|---|
| L9_1_4, frames 40-160 | ~186-189 m/s | reference; the original script gave 189 |
| L9_1_4, whole video | ~193 m/s | agrees with 40-160 within the error |
| L9_7 (dark, dense plume) | ~158 m/s* | the first track used to be false; the first four are now real fast particles |
| L9_2a (very dense) | ~126 m/s* | used to be 66 m/s, with fake slow tracks counted first |

\* assumes 10,000 fps (no `.chd` header for these videos)

---

## 10. Known limits and what to check

- **Always look at `track_gallery.png` and the viewer.** The same speck should sit
  between the red ticks in every crop. The numbers are only as good as the tracks behind
  them.
- **Frame rate.** Without a `.chd` the script asks for it (default 10,000 fps). If it is
  wrong, every m/s value is wrong by the same factor.
- **Scale.** By default, the script calibrates from the known 27.7 mm source hole's
  detected major axis. Automatic detection tests several gamma adjustments and selects
  a spatially consistent result closest to the nominal 250 µm/px scale; the scale
  uncertainty includes scatter across those adjustments. Check the reported hole
  diameter, selected gamma, and source x-coordinate against a physical reference; use
  `--um-per-px` and `--source-x` to override the automatic values. Set `--scale-err` if
  the calibration's actual relative uncertainty is known.
- **Dense videos.** Many short tracks are left out of the all-particle averages. The
  first-10 headline is the robust number.
- **Recall.** About 86 % of trackable particles are found in simulation. A missed
  particle mostly changes the all-particle averages, not the first-10 headline.
- **Very slow particles** (less than their own size per frame) are partly removed by the
  temporal background. Use `--bg-frames 0` for such videos.
- **Particle size.** Size refinement has been checked on synthetic particles, including
  motion-blurred examples, but has not yet been validated against measured particles in
  real videos. Inspect selected tracks and compare estimated sizes against a known scale
  or physical reference before treating the sizes as calibrated measurements.
- **Time reference.** Displayed absolute times start at video frame 0, not at the onset
  of the dense plume. This keeps time consistent across analysis windows; use the same
  video-start reference when comparing launch times between runs.
