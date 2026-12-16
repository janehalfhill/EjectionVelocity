#!/usr/bin/env python3
"""
Ground-truth test for eject_velocity.py on synthetic particles.

Usage:
  python3 simulate.py --inject video.tif --start 40 --end 160
  python3 simulate.py --reuse --out sim_runs/sim_seed1 -- --thresh 6
"""

import argparse
import csv
import os
import subprocess
import sys
import time

import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eject_velocity as ev  # noqa: E402

import tifffile  # noqa: E402


# --------------------------------------------------------------------------- #
# Backgrounds
# --------------------------------------------------------------------------- #
def template_background(path, start, end, median_frames=3):
    """Real frames with the moving particles removed, plus a noise model."""
    pad = median_frames // 2
    raw, stop = ev.load_stack(path, max(0, start - pad), end + pad)
    f = raw.astype(np.float32)
    med = ndi.median_filter(f, size=(median_frames, 1, 1), mode="nearest")
    lo = start - max(0, start - pad)
    n = min(end, stop) - start
    bg = med[lo:lo + n]
    # noise model: a + b * intensity
    resid = (f - med)[lo:lo + n:3, ::2, ::2]
    level = bg[::3, ::2, ::2]
    bins = np.percentile(level, np.linspace(2, 98, 12))
    xs, vs = [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (level >= b0) & (level < b1)
        if m.sum() > 1000:
            r = resid[m]
            xs.append(level[m].mean())
            vs.append((1.4826 * np.median(np.abs(r - np.median(r)))) ** 2)
    b, a = np.polyfit(xs, vs, 1) if len(xs) > 2 else (0.0, 4.0)
    full = 255.0 if raw.dtype == np.uint8 else float(np.iinfo(raw.dtype).max)
    return bg, (max(a, 0.5), max(b, 0.0)), full, raw.dtype


def procedural_background(n, H=512, W=1120, seed=0):
    """Three 4x6 LED panels behind a plume that darkens and recovers."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.full((H, W), 25.0, np.float32)
    for cx in (222, 575, 916):
        for i in range(4):
            for j in range(6):
                x0, y0 = cx - 77 + 51.5 * i, 128 + 52 * j
                r = np.hypot(xx - x0, yy - y0)
                base += 200 * np.exp(-(r / 19.0) ** 6) * (0.85 + 0.15 * np.cos(r / 2.2))
        base += 60 * np.exp(-(((xx - cx) / 150) ** 2 + ((yy - 260) / 190) ** 2))
    for _ in range(150):  # dirt on the window
        x0, y0 = rng.uniform(0, W), rng.uniform(0, H)
        base *= 1 - 0.4 * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * rng.uniform(0.8, 2.5) ** 2))
    bg = np.empty((n, H, W), np.float32)
    for t in range(n):
        # plume
        front = -200 + 30 * t
        dark = 1 / (1 + np.exp((xx - front) / 60))
        trans = 1 - 0.85 * dark * np.exp(-t / 70)
        bg[t] = np.clip(base * trans, 0, 255)
    return bg, (2.0, 0.15), 255.0, np.uint8


# --------------------------------------------------------------------------- #
# Particles
# --------------------------------------------------------------------------- #
def make_particles(rng, n, n_frames, source_x, H, drag_length, main=(0.62, 0.12), early_speed=(38, 52)):
    """Launch parameters resembling the real experiment (frames relative to the clip start)."""
    P = []
    for i in range(n):
        early = rng.random() < 0.15
        if early:  # early fragments
            t0 = rng.uniform(0.1, 0.3) * n_frames
            v0 = rng.uniform(*early_speed)
        else:  # main ejection
            t0 = rng.normal(main[0], main[1]) * n_frames
            v0 = float(np.clip(48 - 28 * (t0 / n_frames - 0.3) + rng.normal(0, 5), 10, 60))
        y0 = rng.uniform(0.15 * H, 0.85 * H)
        ang = -(y0 - H / 2) * 0.012 + rng.normal(0, 2.5)
        P.append(dict(pid=i, t0=t0, v0=v0, x0=source_x, y0=y0, angle=ang, early=early,
                      L=drag_length if drag_length > 0 else np.inf,
                      sigma=rng.uniform(0.7, 1.8), contrast=rng.uniform(0.12, 0.6)))
    return P


def position(p, t):
    """Position and distance travelled since launch, with quadratic drag (or none)."""
    tau = t - p["t0"]
    if tau < 0:
        return None
    s = p["v0"] * tau if np.isinf(p["L"]) else p["L"] * np.log1p(p["v0"] * tau / p["L"])
    a = np.radians(p["angle"])
    return p["x0"] + s * np.cos(a), p["y0"] - s * np.sin(a), s


def speed_at(p, s):
    return p["v0"] if np.isinf(p["L"]) else p["v0"] * np.exp(-s / p["L"])


def render(bg, P, noise, full, lit_level, rng):
    n, H, W = bg.shape
    video = bg.copy()
    truth = []
    for p in P:
        r = int(np.ceil(4 * p["sigma"]))
        for t in range(n):
            pos = position(p, t)
            if pos is None:
                continue
            x, y, s = pos
            if not (-r <= x < W + r and -r <= y < H + r):
                continue
            xi, yi = int(round(x)), int(round(y))
            y0, y1, x0, x1 = max(yi - r, 0), min(yi + r + 1, H), max(xi - r, 0), min(xi + r + 1, W)
            if y0 >= y1 or x0 >= x1:
                continue
            gy, gx = np.mgrid[y0:y1, x0:x1]
            blk = p["contrast"] * np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * p["sigma"] ** 2))
            video[t, y0:y1, x0:x1] *= 1 - blk
            if 0 <= xi < W and 0 <= yi < H:
                b = bg[t, yi, xi]
                snr = p["contrast"] * b / np.sqrt(max(noise[0] + noise[1] * b, 2.0))
                truth.append((p["pid"], t, x, y, float(b > lit_level and snr > 3), speed_at(p, s)))
    if noise[0] > 0 or noise[1] > 0:
        sd = np.sqrt(noise[0] + noise[1] * np.clip(video, 0, None))
        video = video + rng.standard_normal(video.shape).astype(np.float32) * sd
    return np.clip(np.round(video), 0, full), truth


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score(truth, P, out_dir, first, match_r=2.5, min_visible=3, inject=False):
    tracks = {}
    with open(os.path.join(out_dir, "tracks.csv")) as fh:
        for r in csv.DictReader(fh):
            tracks.setdefault(int(r["track"]), []).append(
                (int(r["frame"]) - first, float(r["x_px"]), float(r["y_px"])))
    summ = {}
    with open(os.path.join(out_dir, "summary.csv")) as fh:
        for r in csv.DictReader(fh):
            summ[int(r["track"])] = r

    by_frame = {}
    vis_count = {}
    for pid, t, x, y, vis, v in truth:
        by_frame.setdefault(t, []).append((pid, x, y, v))
        vis_count[pid] = vis_count.get(pid, 0) + int(vis)
    trees = {t: (np.array([[a[1], a[2]] for a in L]), [a[0] for a in L]) for t, L in by_frame.items()}

    res = []
    for k, pts in tracks.items():
        labels = []
        for t, x, y in pts:
            if t in trees:
                xy, ids = trees[t]
                d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
                j = int(np.argmin(d))
                labels.append(ids[j] if d[j] <= match_r else -1)
            else:
                labels.append(-1)
        vals, cnt = np.unique(labels, return_counts=True)
        best = vals[np.argmax(cnt)]
        purity = cnt.max() / len(labels)
        res.append((k, int(best), purity, len(pts)))

    good = [r for r in res if r[1] >= 0 and r[2] >= 0.8]
    if inject:
        bad = [r for r in res if r[1] >= 0 and r[2] < 0.8]
        other = [r for r in res if r[1] < 0]
    else:
        bad = [r for r in res if not (r[1] >= 0 and r[2] >= 0.8)]
        other = []
    found = {}
    for k, pid, pur, n in good:
        found.setdefault(pid, []).append(k)
    Pd = {p["pid"]: p for p in P}
    trackable = [pid for pid, c in vis_count.items() if c >= min_visible]

    lines = []
    lines.append(f"particles simulated            : {len(P)}")
    lines.append(f"  visible in >= {min_visible} frames      : {len(trackable)}")
    lines.append(f"tracks reported                : {len(res)}")
    lines.append(f"  correct (>=80% one particle) : {len(good)}")
    lines.append(f"  {'mixed (injected + other)' if inject else 'false or mixed'}       : {len(bad)}  "
                 f"({100 * len(bad) / max(len(good) + len(bad), 1):.0f}%)")
    if inject:
        lines.append(f"  other (real particles or false): {len(other)}")
    rec = [pid for pid in trackable if pid in found]
    lines.append(f"RECALL (trackable found)       : {len(rec)}/{len(trackable)} = "
                 f"{100 * len(rec) / max(len(trackable), 1):.0f}%")
    for lo, hi in ((3, 5), (5, 8), (8, 12), (12, 99)):
        sel = [pid for pid in trackable if lo <= vis_count[pid] < hi]
        if sel:
            f_ = sum(pid in found for pid in sel)
            lines.append(f"   visible {lo:2d}-{hi - 1:2d} frames : {f_:4d}/{len(sel):<4d} = {100 * f_ / len(sel):3.0f}%")
    frag = [len(v) for v in found.values()]
    if frag:
        lines.append(f"fragmentation (tracks/particle): mean {np.mean(frag):.2f}, max {max(frag)}")
        cov = []
        for pid, ks in found.items():
            pts = sum(n for k, p_, pur, n in good if p_ == pid)
            cov.append(pts / max(vis_count[pid], 1))
        lines.append(f"coverage of visible frames     : median {100 * np.median(cov):.0f}%")

    sp_err, l_err, t_err = [], [], []
    for k, pid, pur, n in good:
        r = summ.get(k)
        if r is None:
            continue
        p = Pd[pid]
        t_mid = (int(r["first_frame"]) + int(r["last_frame"])) / 2 - first
        pos = position(p, t_mid)
        true_v = speed_at(p, pos[2]) if pos else p["v0"]
        sp_err.append(float(r["speed_px_per_frame"]) - true_v)
        if r.get("launch_speed_px_per_frame") and r.get("launch_frame"):
            l_err.append(float(r["launch_speed_px_per_frame"]) - p["v0"])
            t_err.append(float(r["launch_frame"]) - first - p["t0"])
    if sp_err:
        e = np.array(sp_err)
        lines.append(f"speed error (px/frame)         : bias {e.mean():+.2f}, spread (SD) {e.std():.2f}, "
                     f"95% within {np.percentile(np.abs(e), 95):.2f}")
    if l_err:
        e = np.array(l_err)
        lines.append(f"LAUNCH speed error (px/frame)  : bias {e.mean():+.2f}, spread (SD) {e.std():.2f}, "
                     f"95% within {np.percentile(np.abs(e), 95):.2f}")
        e = np.array(t_err)
        lines.append(f"launch time error (frames)     : bias {e.mean():+.2f}, spread (SD) {e.std():.2f}")
    # --- the number that matters: speed of the first particles out of the core
    rows = sorted([r for r in summ.values() if r.get("launch_frame") and r.get("outlier", "0") != "1"],
                  key=lambda r: float(r["launch_frame"]))
    if inject:
        ids = {k for k, pid, pur, n in good}
        rows = [r for r in rows if int(r["track"]) in ids]
    tr_sorted = sorted(trackable, key=lambda pid: Pd[pid]["t0"])
    lines.append("")
    lines.append("EJECTION VELOCITY (launch speed of the first particles out), px/frame:")
    for nn in (10, 20):
        if len(rows) >= nn and len(tr_sorted) >= nn:
            est = np.mean([float(r["launch_speed_px_per_frame"]) for r in rows[:nn]])
            tru = np.mean([Pd[pid]["v0"] for pid in tr_sorted[:nn]])
            lines.append(f"  first {nn:2d} launched    : estimated {est:6.2f}  true {tru:6.2f}  "
                         f"error {est - tru:+.2f} ({100 * (est - tru) / tru:+.1f}%)")
    wave = [] if inject else [r for r in rows if r.get("first_wave") == "1"]
    early = [pid for pid in trackable if Pd[pid]["early"]]
    if inject and early:
        lines.append(f"  early group found   : {sum(pid in found for pid in early)}/{len(early)}")
    if wave and early:
        est = np.mean([float(r["launch_speed_px_per_frame"]) for r in wave])
        tru = np.mean([Pd[pid]["v0"] for pid in early])
        f_early = sum(pid in found for pid in early)
        lines.append(f"  first wave (auto)   : estimated {est:6.2f} (n={len(wave)})  true early group "
                     f"{tru:6.2f} (n={len(early)})  error {est - tru:+.2f} ({100 * (est - tru) / tru:+.1f}%)")
        lines.append(f"  early group found   : {f_early}/{len(early)}")
    return "\n".join(lines)


def generate(a, rng, out, tif, t_start):
    if a.inject:
        raw, _ = ev.load_stack(a.inject, a.start, a.end)
        bg, noise, dtype = raw.astype(np.float32), (0.0, 0.0), raw.dtype
        full = 255.0 if dtype == np.uint8 else float(np.iinfo(dtype).max)
    elif a.template:
        bg, noise, full, dtype = template_background(a.template, a.start, a.end)
    else:
        bg, noise, full, dtype = procedural_background(a.end - a.start, seed=a.seed)
    n, H, W = bg.shape
    bright = float(np.percentile(bg[::max(1, n // 20)], 99.9))
    lit_level = 0.16 * bright
    P = make_particles(rng, a.n_particles, n, a.source_x, H, a.drag_length, a.main_wave, a.early_speed)
    video, truth = render(bg, P, noise, full, lit_level, rng)
    tifffile.imwrite(tif, video.astype(dtype))
    with open(os.path.join(out, "truth_particles.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pid", "launch_frame", "launch_speed_px_per_frame", "angle_deg", "source_x", "source_y",
                    "drag_length_px", "sigma_px", "contrast", "early"])
        for q in P:
            w.writerow([q["pid"], f"{q['t0']:.2f}", f"{q['v0']:.3f}", f"{q['angle']:.2f}", q["x0"],
                        f"{q['y0']:.1f}", q["L"], f"{q['sigma']:.2f}", f"{q['contrast']:.2f}", int(q["early"])])
    with open(os.path.join(out, "truth_positions.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pid", "frame", "x_px", "y_px", "visible", "speed_px_per_frame"])
        for row in truth:
            w.writerow([row[0], row[1], f"{row[2]:.2f}", f"{row[3]:.2f}", int(row[4]), f"{row[5]:.3f}"])
    print(f"synthetic video: {tif}  ({n} frames, {len(P)} particles, noise var = {noise[0]:.1f} + "
          f"{noise[1]:.2f} x I, {time.time() - t_start:.0f} s)")
    return P, truth


def load_truth(out):
    P = []
    with open(os.path.join(out, "truth_particles.csv")) as fh:
        for r in csv.DictReader(fh):
            P.append(dict(pid=int(r["pid"]), t0=float(r["launch_frame"]), v0=float(r["launch_speed_px_per_frame"]),
                          angle=float(r["angle_deg"]), y0=float(r["source_y"]), L=float(r["drag_length_px"]),
                          x0=float(r.get("source_x", -20)), early=r.get("early") == "1"))
    truth = []
    with open(os.path.join(out, "truth_positions.csv")) as fh:
        for r in csv.DictReader(fh):
            truth.append((int(r["pid"]), int(r["frame"]), float(r["x_px"]), float(r["y_px"]),
                          float(r["visible"]), float(r["speed_px_per_frame"])))
    return P, truth


# --------------------------------------------------------------------------- #
def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--template", help="real video to use as background (real particles removed)")
    p.add_argument("--inject", help="real video to inject synthetic particles into, unchanged (real "
                   "particles stay; tracks that are not injected particles count as 'other', not false)")
    p.add_argument("--start", type=int, default=40)
    p.add_argument("--end", type=int, default=160)
    p.add_argument("--n-particles", type=int, default=150)
    p.add_argument("--source-x", type=float, default=-20.0, help="launch x position, px [-20]")
    p.add_argument("--drag-length", type=float, default=0.0, help="quadratic drag length L, px (0 = no drag)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--early-speed", type=float, nargs=2, default=(38, 52), metavar=("LO", "HI"),
                   help="launch speed range of the early fragments, px/frame [38 52]")
    p.add_argument("--main-wave", type=float, nargs=2, default=(0.62, 0.12), metavar=("MEAN", "SD"),
                   help="launch time of the main ejection, as fractions of the clip [0.62 0.12]")
    p.add_argument("--out", default=None, help="folder for the synthetic video and results")
    p.add_argument("--fps", type=float, default=10000.0)
    p.add_argument("--keep-going", action="store_true", help="only generate, don't run the tracker")
    p.add_argument("--tracker", default=os.path.join(HERE, "eject_velocity.py"),
                   help="tracker script to test [eject_velocity.py next to this file]")
    p.add_argument("--reuse", action="store_true", help="reuse the synthetic video already in --out")
    a = p.parse_args(argv)

    out = a.out or os.path.join(HERE, "sim_runs", f"sim_seed{a.seed}")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    t_start = time.time()
    tif = os.path.join(out, "synthetic.tif")
    mode_file = os.path.join(out, "mode.txt")
    if a.reuse and os.path.exists(tif):
        P, truth = load_truth(out)
        if os.path.exists(mode_file) and open(mode_file).read().strip() == "inject":
            a.inject = a.inject or "reused"
        print(f"reusing synthetic video: {tif}")
    else:
        P, truth = generate(a, rng, out, tif, t_start)
        with open(mode_file, "w") as fh:
            fh.write("inject" if a.inject else ("template" if a.template else "procedural"))
    if a.keep_going:
        return

    res_dir = os.path.join(out, "result")
    cmd = [sys.executable, a.tracker, tif, "--fps", str(a.fps),
           "--out", res_dir, "--no-viewer", "--no-plots", "--source-x", str(a.source_x)] + extra
    print("running:", " ".join(cmd[1:]))
    t1 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-3000:])
        sys.exit("tracker failed")
    for line in r.stdout.splitlines():
        if line.startswith(("detect", "search", "tracks", "null", "drag", "note")):
            print("   " + line)
    print(f"   tracker time: {time.time() - t1:.0f} s\n")
    report = score(truth, P, res_dir, first=0, inject=bool(a.inject))
    print(report)
    with open(os.path.join(out, "score.txt"), "w") as fh:
        fh.write(report + "\n")


if __name__ == "__main__":
    main()
