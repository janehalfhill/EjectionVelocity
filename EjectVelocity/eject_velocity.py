#!/usr/bin/env python3
"""
Ejection velocity of particles in Phantom high-speed videos.

Tracks the dark specks in front of the LED backlight, extrapolates each one
back to the source and reports the ejection velocity (first particles out),
the average velocities and their errors. See README.md for details.

Usage:
  python3 eject_velocity.py                     # asks for the video and frames; detects source and scale
  python3 eject_velocity.py video.tif --start 40 --end 160  # detects source and scale
  python3 eject_velocity.py video.avi --start 40 --end 160  # detects source and scale
  python3 eject_velocity.py video.avi --start 40 --end 160 --um-per-px 254  # manual scale override
  python3 eject_velocity.py -h                  # all options
"""

import argparse
import csv
import os
import re
import struct
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from itertools import chain

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

try:
    import tifffile
except ImportError:
    sys.exit("tifffile is required:  pip install tifffile")

DEFAULT_FPS = 10000.0          # the Phantom recordings so far
DEFAULT_END_FRAME = 800
COLLEAGUE_WINDOW_SCALE = 1.5
SOURCE_HOLE_DIAMETER_MM = 27.7
EXPECTED_UM_PER_PX = 250.0  # Nominal scale used to bound and rank aperture candidates.
SOURCE_DETECTION_GAMMAS = (0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0)
LIT_STEP = 4                # lit masks are stored at 1/4 resolution
PARALLEL_WORKERS = 4


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def find_chd(video_path):
    """Return the Phantom header next to a TIFF or AVI video, or None."""
    base, ext = os.path.splitext(video_path)
    for cand in (base + ext.lstrip(".") + ".chd", base + ".chd", video_path + ".chd"):
        if os.path.exists(cand):
            return cand
    return None


def read_chd(path):
    """Read the frame rate and camera name from a Phantom .chd header.

    Uses the uint32 frame rate at SETUP+768 when sane, else the uint16 one at SETUP+0.
    """
    info = {}
    with open(path, "rb") as f:
        d = f.read()
    if d[:2] != b"CI":
        return info
    off_setup = struct.unpack_from("<I", d, 28)[0]
    info["image_count"] = struct.unpack_from("<I", d, 20)[0]
    fr16 = struct.unpack_from("<H", d, off_setup)[0]
    fr32 = struct.unpack_from("<I", d, off_setup + 768)[0] if len(d) >= off_setup + 772 else 0
    info["fps"] = float(fr32 if 0 < fr32 < 10_000_000 else fr16)
    i = d.find(b"Phantom")
    if i >= 0:
        info["camera"] = d[i:d.find(b"\x00", i)].decode(errors="ignore")
    return info


def load_stack(path, start, end, progress=None):
    """Load frames [start, end) of a TIFF stack; return the frames and the end index."""
    with warnings.catch_warnings(), tifffile.TiffFile(path) as tf:
        warnings.simplefilter("ignore")
        n = len(tf.pages)
        end = n if end is None else min(end, n)
        pages = []
        for k, i in enumerate(range(start, end)):
            pages.append(tf.pages[i].asarray())
            if progress and (k % 20 == 0 or i == end - 1):
                progress(k + 1, end - start)
        frames = np.stack(pages)
    if frames.ndim == 4:  # RGB export -> grey
        frames = frames.mean(-1).astype(frames.dtype)
    return frames, end


def load_avi(path, start, end, progress=None):
    """Load frames [start, end) of an AVI; return the grayscale frames and actual end index."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("opencv-python-headless is required to read AVI files: "
                           "pip install opencv-python-headless") from exc

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise OSError(f"could not open AVI video: {path}")
    try:
        count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        stop = min(end, count) if end is not None and count > 0 else end
        if stop is None and count > 0:
            stop = count
        if start and not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
            for _ in range(start):
                ok, _ = cap.read()
                if not ok:
                    raise ValueError(f"could not seek to frame {start} in {path}")

        pages = []
        frame_index = start
        while stop is None or frame_index < stop:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.ndim == 3:
                frame = frame.mean(axis=-1).astype(frame.dtype)
            pages.append(frame)
            frame_index += 1
            if progress and ((frame_index - start - 1) % 20 == 0
                             or (stop is not None and frame_index == stop)):
                progress(frame_index - start, (stop - start) if stop is not None else 0)
        if not pages:
            raise ValueError(f"no frames could be read from {path} starting at frame {start}")
        return np.stack(pages), frame_index
    finally:
        cap.release()


def load_video(path, start, end, progress=None):
    """Load a TIFF stack or AVI video."""
    if os.path.splitext(path)[1].lower() == ".avi":
        return load_avi(path, start, end, progress)
    return load_stack(path, start, end, progress)


def _detect_source_and_scale_at_gamma(frames, gamma):
    """Find the source aperture after applying one brightness gamma."""
    import cv2

    if frames.ndim != 3 or not len(frames):
        raise ValueError("the video contains no frames suitable for source detection")

    height, width = frames.shape[1:]
    x1 = min(width, max(80, int(round(width * 0.1))))
    y0, y1 = int(round(height * 0.15)), int(round(height * 0.85))
    expected_radius = SOURCE_HOLE_DIAMETER_MM * 1000 / (2 * EXPECTED_UM_PER_PX)
    min_radius = max(20, int(expected_radius * 0.65))
    max_radius = int(expected_radius * 1.5)
    accepted_radius = (expected_radius * 0.8, expected_radius * 1.25)
    clahe = cv2.createCLAHE(clipLimit=4, tileGridSize=(4, 8))

    def candidates(frame, frame_index):
        roi = np.asarray(frame[y0:y1, :x1])
        if roi.dtype != np.uint8:
            roi = roi.astype(np.float32)
            lo, hi = np.percentile(roi, (1, 99))
            if hi <= lo:
                return []
            roi = np.clip((roi - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        image = np.clip(
            (roi.astype(np.float32) / 255.0) ** gamma * 255.0, 0, 255
        ).astype(np.uint8)
        found = []
        angles = np.linspace(0, 2 * np.pi, 80, endpoint=False, dtype=np.float32)
        inner_y, inner_x = np.mgrid[-0.25:0.26:11j, -0.25:0.26:11j]
        inner_mask = inner_x ** 2 + inner_y ** 2 <= 0.25 ** 2
        image = clahe.apply(image)
        for stretch in (6, 7):
            stretched = cv2.resize(image, None, fx=stretch, fy=1, interpolation=cv2.INTER_CUBIC)
            stretched = cv2.medianBlur(stretched, 5)
            circles = cv2.HoughCircles(stretched, cv2.HOUGH_GRADIENT, dp=1, minDist=20,
                                       param1=40, param2=22, minRadius=min_radius, maxRadius=max_radius)
            if circles is None:
                continue
            for x, y, radius in circles[0]:
                if not accepted_radius[0] <= radius <= accepted_radius[1]:
                    continue
                cx, cy = float(x / stretch), float(y + y0)
                if not (0 <= cx <= width * 0.08 and height * 0.25 <= cy <= height * 0.75):
                    continue

                ring_x = (x + radius * np.cos(angles)).astype(np.float32)[None, :]
                ring_y = (y + radius * np.sin(angles)).astype(np.float32)[None, :]
                ring = cv2.remap(stretched, ring_x, ring_y, cv2.INTER_LINEAR).mean()
                disk_x = (x + radius * inner_x[inner_mask]).astype(np.float32)[None, :]
                disk_y = (y + radius * inner_y[inner_mask]).astype(np.float32)[None, :]
                disk = cv2.remap(stretched, disk_x, disk_y, cv2.INTER_LINEAR).mean()
                contrast = float(ring - disk)
                if contrast < 8:
                    continue
                score = (contrast - 0.05 * abs(cx - width * 0.035)
                         - 0.015 * abs(cy - height * 0.48)
                         - 0.1 * abs(float(radius) - expected_radius))
                found.append((frame_index, cx, cy, float(radius), contrast, score))
        return sorted(found, key=lambda item: item[5], reverse=True)[:3]

    def best_cluster(found):
        if not found:
            return []
        best = []
        for anchor in found:
            per_frame = {}
            for item in found:
                if (abs(item[1] - anchor[1]) <= max(7, width * 0.01)
                        and abs(item[2] - anchor[2]) <= max(14, height * 0.03)
                        and abs(item[3] - anchor[3]) <= max(10, expected_radius * 0.2)):
                    current = per_frame.get(item[0])
                    if current is None or item[5] > current[5]:
                        per_frame[item[0]] = item
            cluster = list(per_frame.values())
            if (len(cluster), np.median([item[5] for item in cluster])) > (
                    len(best), np.median([item[5] for item in best]) if best else -np.inf):
                best = cluster
        return best

    def sample(indices):
        found = []
        for index in indices:
            found.extend(candidates(frames[index], int(index)))
        return best_cluster(found)

    first_count = min(len(frames), 61)
    first_indices = np.unique(np.linspace(0, first_count - 1, min(first_count, 15), dtype=int))
    cluster = sample(first_indices)
    if len(cluster) < min(2, len(frames)) and len(frames) > first_count:
        all_indices = np.unique(np.linspace(0, len(frames) - 1, min(len(frames), 31), dtype=int))
        cluster = sample(all_indices)
    minimum_detections = min(2, len(frames))
    if len(cluster) < minimum_detections:
        raise ValueError("could not consistently detect the dark hole between its bright rims")

    radii = np.asarray([item[3] for item in cluster])
    radius = float(np.median(radii))
    radius_mad = float(np.median(np.abs(radii - radius)))
    relative_error = max(0.05, 1.4826 * radius_mad / radius)
    if relative_error > 0.2:
        raise ValueError("the detected hole size varies too much between frames")

    return {
        "source_x": float(np.median([item[1] for item in cluster])),
        "source_y": float(np.median([item[2] for item in cluster])),
        "major_diameter_px": 2 * radius,
        "um_per_px": SOURCE_HOLE_DIAMETER_MM * 1000 / (2 * radius),
        "relative_error": relative_error,
        "detections": len(cluster),
    }


def detect_source_and_scale(frames):
    """Search gamma adjustments and select a consistent, plausible aperture."""
    if frames.ndim != 3 or not len(frames):
        raise ValueError("the video contains no frames suitable for source detection")

    results = []
    for gamma in SOURCE_DETECTION_GAMMAS:
        try:
            result = _detect_source_and_scale_at_gamma(frames, gamma)
        except ValueError:
            continue
        result["gamma"] = gamma
        results.append(result)

    if not results:
        raise ValueError(
            "could not consistently detect the dark hole between its bright rims "
            "after automatic brightness adjustment"
        )

    height, width = frames.shape[1:]
    median_x = float(np.median([result["source_x"] for result in results]))
    median_y = float(np.median([result["source_y"] for result in results]))
    consistent = [
        result for result in results
        if abs(result["source_x"] - median_x) <= max(12, width * 0.015)
        and abs(result["source_y"] - median_y) <= max(20, height * 0.05)
    ]
    if not consistent:
        raise ValueError("automatic brightness adjustments did not agree on the aperture center")

    expected_diameter = SOURCE_HOLE_DIAMETER_MM * 1000 / EXPECTED_UM_PER_PX
    expected_x = width * 0.035
    expected_y = height * 0.48

    def selection_score(result):
        diameter_error = abs(np.log(result["major_diameter_px"] / expected_diameter))
        center_error = np.hypot(
            (result["source_x"] - expected_x) / max(1, width * 0.015),
            (result["source_y"] - expected_y) / max(1, height * 0.04),
        )
        return diameter_error + 0.1 * result["relative_error"] + 0.01 * center_error

    selected = dict(min(consistent, key=selection_score))
    diameters = np.asarray([result["major_diameter_px"] for result in consistent])
    median_diameter = float(np.median(diameters))
    gamma_scatter = float(
        1.4826 * np.median(np.abs(diameters - median_diameter)) / median_diameter
    )
    if gamma_scatter > 0.2:
        raise ValueError("the detected aperture size varies too much across brightness adjustments")

    selected["relative_error"] = max(selected["relative_error"], gamma_scatter)
    selected["gamma_scatter"] = gamma_scatter
    return selected


# --------------------------------------------------------------------------- #
# Image processing
# --------------------------------------------------------------------------- #
class Steps:
    """Terminal progress bar per step: percentage, elapsed time and time left."""

    def __init__(self, names, quiet=False):
        self.names, self.quiet = list(names), quiet
        self.t_start = time.time()

    @staticmethod
    def _clock(sec):
        sec = int(round(sec))
        return f"{sec // 60}:{sec % 60:02d}"

    def bar(self, name, unit="frames"):
        """Start a step and return its update function f(i, n)."""
        k = self.names.index(name) + 1 if name in self.names else 0
        tag = f"[{k}/{len(self.names)}] " if k else ""
        t0 = time.time()

        def show(i, n):
            if self.quiet or n <= 0:
                return
            frac = min(max(i / n, 0.0), 1.0)
            el = time.time() - t0
            left = f", ~{self._clock(el / frac - el)} left" if 0.02 < frac < 1 else ""
            fill = int(round(20 * frac))
            print(f"\r{tag}{name:<37s}[{'#' * fill}{'-' * (20 - fill)}] {100 * frac:3.0f}%  "
                  f"{i:>6d}/{n} {unit}   {self._clock(el)} elapsed{left}      ",
                  end="\n" if i >= n else "", flush=True)
        return show

    def note(self, text):
        if not self.quiet:
            print(f"      {text}   (total {self._clock(time.time() - self.t_start)})", flush=True)


def contrast(frames, bg_sigma, bg_frames, full_scale, black=0.0):
    """Return each frame's darkness relative to its background, and a smoothed background.

    The background is a running median over bg_frames frames, so anything static drops out while
    moving particles stay.
    """
    f = frames.astype(np.float32) - np.float32(black)
    if bg_frames and bg_frames > 1:
        B = ndi.median_filter(f, size=(bg_frames, 1, 1), mode="nearest")
    else:
        B = np.stack([ndi.gaussian_filter(x, bg_sigma) for x in f])
    eps = 0.02 * (full_scale - black)
    smooth = np.stack([ndi.gaussian_filter(x, bg_sigma) for x in B])
    return (B - f) / (np.maximum(B, 0) + eps), smooth


def local_noise(img, lit, block=32):
    """Robust (MAD) noise level of img in blocks, interpolated to full size."""
    H, W = img.shape
    nb0, nb1 = max(H // block, 1), max(W // block, 1)
    h, w = nb0 * block, nb1 * block
    v = np.where(lit[:h, :w], img[:h, :w], np.nan).reshape(nb0, block, nb1, block)
    v = v.transpose(0, 2, 1, 3).reshape(nb0, nb1, -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(v, axis=2)
        sig = 1.4826 * np.nanmedian(np.abs(v - med[..., None]), axis=2)
    glob = 1.4826 * np.median(np.abs(img[lit] - np.median(img[lit]))) if lit.any() else 1.0
    sig = np.where(np.isfinite(sig) & (sig > 0), sig, glob)
    sig = np.maximum(ndi.median_filter(sig, 3, mode="nearest"), 0.5 * glob)  # avoid near-zero noise in sparse blocks
    return ndi.zoom(sig, (H / nb0, W / nb1), order=1, mode="nearest")[:H, :W] + 1e-12


def noise_by_level(v, bg, lit, nbins=8, step=3):
    """Median and robust (MAD) noise of v as a function of the background level bg."""
    b, x = bg[::step, ::step][lit[::step, ::step]], v[::step, ::step][lit[::step, ::step]]
    if b.size < 50:
        b, x = bg.ravel()[::step], v.ravel()[::step]
    med0 = np.median(x)
    glob = 1.4826 * np.median(np.abs(x - med0)) + 1e-12
    edges = np.unique(np.quantile(b, np.linspace(0, 1, nbins + 1)))
    cen, meds, sigs = [], [], []
    if len(edges) > 2:
        idx = np.clip(np.searchsorted(edges, b, side="right") - 1, 0, len(edges) - 2)
        for k in range(len(edges) - 1):
            sel = idx == k
            if sel.sum() < 100:
                continue
            m = np.median(x[sel])
            cen.append(np.median(b[sel])); meds.append(m)
            sigs.append(1.4826 * np.median(np.abs(x[sel] - m)))
    if len(cen) < 2:
        return med0, glob
    sigs = np.maximum(sigs, 0.25 * glob)   # saturated or flat levels: no near-zero noise
    return np.interp(bg, cen, meds), np.interp(bg, cen, sigs)


def detect(img, lit, sigma, thresh_k, min_sep, blob_ratio, noise="level", bg=None, scales=(1.0,),
           big_ratio=0.15):
    """Find dark specks (LoG peaks above thresh_k noise units) in lit pixels, at one or more sizes.

    With noise="level" the noise is measured per background brightness, so dim and bright areas each
    get their own. The Hessian ratio test rejects edges of LEDs and of the plume; larger sizes accept
    elongated (motion-blurred) specks. Returns rows of (y, x, score, sigma_px).
    """
    H, W = img.shape
    cands = []
    for sc in scales:
        sg = sigma * sc
        sm = ndi.gaussian_filter(img, sg)
        gy = np.gradient(sm, axis=0)
        hyy = np.gradient(gy, axis=0)
        hxy = np.gradient(gy, axis=1)
        hxx = np.gradient(np.gradient(sm, axis=1), axis=1)
        # eigenvalues of -H (positive at a dark speck)
        tr, rt = -(hxx + hyy) / 2, np.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2)
        l1, l2 = tr + rt, tr - rt          # l1 >= l2
        roundish = (l2 > 0) & (l2 >= (blob_ratio if sc == scales[0] else big_ratio) * l1)

        log = -ndi.gaussian_laplace(img, sg) * sg ** 2
        if noise == "level" and bg is not None:
            med, sig = noise_by_level(log, bg, lit)
            z = (log - med) / sig
        else:
            vals = log[lit] if lit.any() else log.ravel()
            med = np.median(vals)
            if noise == "local":
                z = (log - med) / local_noise(log - med, lit)
            else:
                z = (log - med) / (1.4826 * np.median(np.abs(vals - med)) + 1e-12)   # robust (MAD)
        ms = max(min_sep, int(round(min_sep * sc)))
        peaks = (z == ndi.maximum_filter(z, size=2 * ms + 1)) & (z > thresh_k) & lit & roundish
        r = max(1, int(round(sc)))
        for y, x in zip(*np.nonzero(peaks)):
            # sub-pixel position: weighted centroid of the neighbourhood
            y0, y1, x0, x1 = max(y - r, 0), min(y + r + 1, H), max(x - r, 0), min(x + r + 1, W)
            w = np.clip(z[y0:y1, x0:x1], 0, None)
            gyy, gxx = np.mgrid[y0:y1, x0:x1]
            sw = w.sum()
            cands.append(((gyy * w).sum() / sw, (gxx * w).sum() / sw, z[y, x], ms, sg, log[y, x]))
    if not cands:
        return np.zeros((0, 4))
    cands = np.array(cands)
    if len(scales) > 1:
        # Detection confidence chooses the location; the raw LoG response chooses its size.
        cands = cands[np.argsort(-cands[:, 2])]
        keep = []
        size_scores = []
        for c in cands:
            overlap = next((i for i, k in enumerate(keep)
                            if np.hypot(c[0] - k[0], c[1] - k[1]) <= max(c[3], k[3])), None)
            if overlap is None:
                keep.append(c)
                size_scores.append(c[5])
            elif c[5] > size_scores[overlap]:
                size_scores[overlap] = c[5]
                keep[overlap][4] = c[4]
        cands = np.array([(*c[:4], c[4]) for c in keep])
    return cands[:, [0, 1, 2, 4]]


def particle_diameter_mm(sigma_px, um_per_px):
    """Convert the fitted Gaussian width to an apparent particle diameter in mm."""
    if um_per_px is None or not np.isfinite(um_per_px) or um_per_px <= 0:
        return None
    if not np.isfinite(sigma_px) or sigma_px <= 0:
        return None
    return float(2 * np.sqrt(2 * np.log(2)) * sigma_px * um_per_px / 1000)


def particle_phi(sigma_px, um_per_px):
    """Estimate a particle's half-Phi class from its apparent Gaussian FWHM."""
    diameter_mm = particle_diameter_mm(sigma_px, um_per_px)
    if diameter_mm is None:
        return None
    phi = np.log2(diameter_mm)
    return float(np.floor(phi * 2 + 0.5) / 2)


def particle_size_band(diameter_mm):
    """Return the requested strict diameter band, or None when size is unavailable."""
    if diameter_mm is None or not np.isfinite(diameter_mm):
        return None
    if diameter_mm < 1:
        return "small"
    if diameter_mm > 2:
        return "large"
    return "middle"


def refine_particle_sigma(frame, y, x, vy, vx, radius=18):
    """Estimate particle width locally, perpendicular to motion, with a sub-scale LoG fit."""
    H, W = frame.shape
    cy, cx = int(round(y)), int(round(x))
    if cy < radius or cy >= H - radius or cx < radius or cx >= W - radius:
        return None
    patch = frame[cy - radius:cy + radius + 1, cx - radius:cx + radius + 1].astype(float)
    gy, gx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    rr = np.hypot(gy, gx)
    ring = patch[(rr >= 13) & (rr <= 17)]
    background = float(np.median(ring))
    noise = 1.4826 * float(np.median(np.abs(ring - background)))
    darkness = np.clip(background - patch - 1.5 * noise, 0, None)

    scales = np.geomspace(0.6, 6.0, 13)
    center = rr <= 2.5
    response = np.array([
        np.max(-ndi.gaussian_laplace(darkness, scale, mode="nearest")[center] * scale ** 2)
        for scale in scales
    ])
    peak = int(np.argmax(response))
    if response[peak] <= 0:
        return None
    sigma_log = float(scales[peak])
    if 0 < peak < len(scales) - 1:
        a, b, _ = np.polyfit(np.log(scales[peak - 1:peak + 2]),
                             np.log(np.maximum(response[peak - 1:peak + 2], 1e-12)), 2)
        if a < 0:
            sigma_log = float(np.exp(-b / (2 * a)))

    speed = np.hypot(vy, vx)
    if speed <= 0:
        return None
    along = (gy * vy + gx * vx) / speed
    across = (gy * -vx + gx * vy) / speed
    mask = (np.abs(across) <= max(3.0, 4 * sigma_log)) & (np.abs(along) <= radius - 2)
    weights = ndi.gaussian_filter(darkness, 0.5) * mask
    mass = float(weights.sum())
    if mass <= 0:
        return None
    mean = float((weights * across).sum() / mass)
    variance = float((weights * (across - mean) ** 2).sum() / mass)
    return float(np.sqrt(max(variance - 1 / 12, 0.0)))


def refine_track_size(raw, track, fit, strong):
    """Return a stable local width estimate using up to five strong detections."""
    ids = np.flatnonzero(track[:, 3] >= strong)
    if len(ids) < 3:
        return None
    ids = ids[np.unique(np.linspace(0, len(ids) - 1, min(5, len(ids))).round().astype(int))]
    sizes = [
        refine_particle_sigma(raw[int(track[i, 0])], track[i, 1], track[i, 2], fit["vy"], fit["vx"])
        for i in ids
    ]
    sizes = np.asarray([size for size in sizes if size is not None], dtype=float)
    if len(sizes) < 3:
        return None
    median = float(np.median(sizes))
    mad = float(1.4826 * np.median(np.abs(sizes - median)))
    if mad > max(0.5, 0.35 * median):
        return None
    return median


def xcorr_shift(a, b, exclude_r=8, max_shift=80):
    """Return the dominant shift (dx, dy, peak) between two darkness images, ignoring near-zero shifts."""
    a = a - a.mean(); b = b - b.mean()
    norm = np.sqrt((a * a).sum() * (b * b).sum())
    if norm == 0:
        return 0.0, 0.0, 0.0
    c = fftconvolve(b, a[::-1, ::-1], mode="same") / norm
    cy, cx = c.shape[0] // 2, c.shape[1] // 2
    ms = min(max_shift, cy - 1, cx - 1)
    win = c[cy - ms:cy + ms + 1, cx - ms:cx + ms + 1].copy()
    gy, gx = np.mgrid[-ms:ms + 1, -ms:ms + 1]
    win[np.hypot(gy, gx) <= exclude_r] = -np.inf
    iy, ix = np.unravel_index(np.argmax(win), win.shape)
    if np.hypot(gy[iy, ix], gx[iy, ix]) <= exclude_r + 1.5:
        return 0.0, 0.0, 0.0  # peak at the edge of the excluded zone: no real motion
    return float(gx[iy, ix]), float(gy[iy, ix]), float(win[iy, ix])


def process(raw, a, lit_level, quiet=False, progress=None, parallel=False):
    """Detect specks in every frame; also return bulk shifts and low-resolution lit masks."""
    n = len(raw)
    hw = a.bg_frames // 2 if a.bg_frames > 1 else 0
    full = (255.0 if raw.dtype == np.uint8 else
            float(np.iinfo(raw.dtype).max) if np.issubdtype(raw.dtype, np.integer) else float(raw.max()))
    min_sep = max(2, int(round(2 * a.sigma)))
    roi = None
    if a.roi:
        x0, y0, x1, y1 = a.roi
        roi = np.zeros(raw.shape[1:], bool)
        roi[y0:y1, x0:x1] = True

    detections, bulk, lits, prev = [], [], [], None
    chunk = 40
    pool = ThreadPoolExecutor(max_workers=PARALLEL_WORKERS) if parallel else None
    try:
        for c0 in range(0, n, chunk):
            c1 = min(n, c0 + chunk)
            lo, hi = max(0, c0 - hw), min(n, c1 + hw)
            dark, bg = contrast(raw[lo:hi], a.bg_sigma, a.bg_frames, full, a.black)

            def detect_frame(i):
                lit = bg[i] > lit_level
                if roi is not None:
                    lit &= roi
                found = detect(dark[i], lit, a.sigma, min(a.thresh_weak, a.thresh), min_sep,
                               a.blob_ratio, a.noise, bg[i], a.scales, a.blob_ratio_big)
                return found, lit

            indices = range(c0 - lo, c1 - lo)
            results = pool.map(detect_frame, indices) if pool else map(detect_frame, indices)
            for i, (found, lit) in zip(indices, results):
                detections.append(found)
                lits.append(lit[::LIT_STEP, ::LIT_STEP].copy())
                cur = np.clip(dark[i], 0, None) * lit
                bulk.append(xcorr_shift(prev, cur) if prev is not None else (0.0, 0.0, 0.0))
                prev = cur
                if progress and (lo + i + 1) % 5 == 0:
                    progress(lo + i + 1, n)
            if progress:
                progress(c1, n)
    finally:
        if pool:
            pool.shutdown()
    return detections, np.array(bulk), lits


def motion_prior(detections, strong, vmax=80.0, tol=2.0, min_speed=3.0):
    """Estimate the direction and speed range from straight 3-frame triplets.

    Triplets in the opposite direction measure the chance level, which is subtracted.
    """
    vel = []
    strong_det = [d[d[:, 2] >= strong] for d in detections]
    for f in range(len(detections) - 2):
        A, B, C = strong_det[f:f + 3]
        if not (len(A) and len(B) and len(C)):
            continue
        lists = cKDTree(B[:, :2]).query_ball_point(A[:, :2], vmax)
        lens = np.fromiter(map(len, lists), int, len(lists))
        if not lens.sum():
            continue
        r = np.repeat(np.arange(len(A)), lens)
        c = np.fromiter(chain.from_iterable(lists), int, lens.sum())
        dy, dx = B[c, 0] - A[r, 0], B[c, 1] - A[r, 1]
        ok = np.hypot(dy, dx) >= min_speed
        dist, _ = cKDTree(C[:, :2]).query(np.column_stack([B[c, 0] + dy, B[c, 1] + dx])[ok],
                                          distance_upper_bound=tol)
        good = np.isfinite(dist)
        vel.append(np.column_stack([dx[ok][good], dy[ok][good]]))
    if not vel:
        return None
    v = np.vstack(vel)
    if len(v) < 10:
        return None
    ang = np.degrees(np.arctan2(-v[:, 1], v[:, 0]))
    sp = np.hypot(v[:, 0], v[:, 1])
    h, e = np.histogram(ang, bins=36, range=(-180, 180))
    hs = h + 0.5 * (np.roll(h, 1) + np.roll(h, -1))
    peak = e[np.argmax(hs)] + 5
    cone = angle_diff(ang, peak) <= 30
    opp = angle_diff(ang, peak + 180) <= 30
    direction = float(np.degrees(np.arctan2(np.sin(np.radians(ang[cone])).sum(),
                                            np.cos(np.radians(ang[cone])).sum())))
    bins = np.arange(0, vmax + 2, 2.0)
    net = np.clip(np.histogram(sp[cone], bins)[0] - np.histogram(sp[opp], bins)[0], 0, None)
    if net.sum() < 5:
        return None
    cdf = np.cumsum(net) / net.sum()
    pct = lambda q: float(bins[np.searchsorted(cdf, q) + 1])
    return dict(angle=direction, p02=pct(0.02), p98=pct(0.98), median=pct(0.5),
                n=int(cone.sum()), n_opp=int(opp.sum()))



def summarise_bulk(bm, r_min=0.05):
    """Direction and speed spread of the cross-correlation shifts with a clear peak."""
    good = bm[(bm[:, 2] >= r_min) & (np.hypot(bm[:, 0], bm[:, 1]) > 0)]
    if len(good) < 3:
        return None
    sp = np.hypot(good[:, 0], good[:, 1])
    ang = np.degrees(np.arctan2(-np.median(good[:, 1]), np.median(good[:, 0])))
    return dict(speed=float(np.median(sp)), p10=float(np.percentile(sp, 10)),
                p90=float(np.percentile(sp, 90)), angle=float(ang), n=len(good))


# --------------------------------------------------------------------------- #
# Tracking
# --------------------------------------------------------------------------- #
def angle_diff(a, b):
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def match_sparse(rows, cols, cost):
    """Minimum-cost one-to-one matching, solved separately for each group of competing candidates."""
    if len(rows) == 0:
        return []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    rows, cols, cost = np.asarray(rows), np.asarray(cols), np.asarray(cost, float)
    ur, ri = np.unique(rows, return_inverse=True)
    uc, ci = np.unique(cols, return_inverse=True)
    nr = len(ur)
    g = coo_matrix((np.ones(len(rows)), (ri, nr + ci)), shape=(nr + len(uc),) * 2)
    _, lab = connected_components(g, directed=False)
    comp = lab[ri]
    order = np.argsort(comp, kind="stable")
    out = []
    for grp in np.split(order, np.flatnonzero(np.diff(comp[order])) + 1):
        if len(grp) == 1:
            k = grp[0]
            out.append((rows[k], cols[k]))
            continue
        gr, gri = np.unique(ri[grp], return_inverse=True)
        gc, gci = np.unique(ci[grp], return_inverse=True)
        M = np.full((len(gr), len(gc)), 1e6)
        np.minimum.at(M, (gri, gci), cost[grp])
        r, c = linear_sum_assignment(M)
        out += [(ur[gr[a]], uc[gc[b]]) for a, b in zip(r, c) if M[a, b] < 1e6]
    return out


def _slope(t, v):
    tc = t - t.mean()
    return float((tc * (v - v.mean())).sum() / (tc * tc).sum())


def _update_motion(tr, max_acc=2.0):
    """Update a track's predicted velocity; long tracks also get a deceleration term for drag."""
    p = np.array(tr["pts"][-8:])
    t = p[:, 0] - p[-1, 0]
    if len(p) >= 6:
        A = np.vstack([t ** 2, t, np.ones_like(t)]).T
        cy, *_ = np.linalg.lstsq(A, p[:, 1], rcond=None)
        cx, *_ = np.linalg.lstsq(A, p[:, 2], rcond=None)
        acc = np.clip([2 * cy[0], 2 * cx[0]], -max_acc, max_acc)
        tr["anchor"] = (p[-1, 0], cy[2], cx[2])
        tr["vel"] = (cy[1], cx[1])
        tr["acc"] = (float(acc[0]), float(acc[1]))
    elif len(p) >= 3:
        q = p[-6:]
        tr["vel"] = (_slope(q[:, 0], q[:, 1]), _slope(q[:, 0], q[:, 2]))
        tc = q[:, 0] - q[:, 0].mean()
        tr["anchor"] = (p[-1, 0], q[:, 1].mean() + tr["vel"][0] * (p[-1, 0] - q[:, 0].mean()),
                        q[:, 2].mean() + tr["vel"][1] * (p[-1, 0] - q[:, 0].mean()))
        tr["acc"] = (0.0, 0.0)
    else:
        dt = p[1, 0] - p[0, 0]
        tr["vel"] = ((p[1, 1] - p[0, 1]) / dt, (p[1, 2] - p[0, 2]) / dt)
        tr["anchor"] = tuple(p[-1, :3])
        tr["acc"] = (0.0, 0.0)


def link(detections, speed_range, direction, dir_tol, max_pred_err, max_gap, strong, progress=None):
    """Link detections frame to frame into tracklets, predicting each next position.

    Tracks start only on strong detections but may continue through weak ones. Returns arrays of
    (frame, y, x, score, LoG sigma in px).
    """
    vmin, vmax = speed_range
    trees = [cKDTree(d[:, :2]) if len(d) else None for d in detections]
    active, done = [], []   # track: pts=[(f,y,x,score,sigma_px)], vel=(vy,vx)|None, miss
    for f, det in enumerate(detections):
        if progress and (f % 10 == 0 or f == len(detections) - 1):
            progress(f + 1, len(detections))
        tree = trees[f]
        R, C, W = [], [], []
        if active and tree is not None:
            old = [i for i, t in enumerate(active) if t["vel"] is not None]
            new = [i for i, t in enumerate(active) if t["vel"] is None]
            if old:
                last = np.array([active[i]["anchor"] for i in old])
                vel = np.array([active[i]["vel"] for i in old])
                acc = np.array([active[i]["acc"] for i in old])
                dt = f - last[:, 0]
                pred = last[:, 1:3] + vel * dt[:, None] + 0.5 * acc * (dt ** 2)[:, None]
                tol = max_pred_err * (1 + 0.5 * (dt - 1))
                for k, lst in enumerate(tree.query_ball_point(pred, tol)):
                    if lst:
                        d = np.hypot(*(det[lst, :2] - pred[k]).T)
                        R += [old[k]] * len(lst); C += lst; W += list(d * max_pred_err / tol[k])
            if new:
                last = np.array([active[i]["pts"][-1][:3] for i in new])
                dt = f - last[:, 0]
                lists = tree.query_ball_point(last[:, 1:3], vmax * dt)
                lens = np.fromiter(map(len, lists), int, len(lists))
                if lens.sum():
                    r = np.repeat(np.arange(len(new)), lens)
                    c = np.fromiter(chain.from_iterable(lists), int, lens.sum())
                    dy = (det[c, 0] - last[r, 1]) / dt[r]
                    dx = (det[c, 1] - last[r, 2]) / dt[r]
                    sp = np.hypot(dy, dx)
                    ok = (sp >= vmin) & (sp <= vmax) & (det[c, 2] >= strong)
                    if direction is not None:
                        ok &= angle_diff(np.degrees(np.arctan2(-dy, dx)), direction) <= dir_tol
                    r, c, dy, dx, sp = r[ok], c[ok], dy[ok], dx[ok], sp[ok]
                    # fresh links cost more so established tracks win; frames f+1 and f+2 confirming
                    # the line lower the cost (in dense fields one chance confirmation is common)
                    cost = 3.2 * max_pred_err + 0.002 * sp
                    for k in (1, 2):
                        nxt = trees[f + k] if f + k < len(trees) else None
                        if nxt is None or not len(c):
                            continue
                        tol_k = max_pred_err * (1 + 0.5 * (k - 1))
                        dist, _ = nxt.query(np.column_stack([det[c, 0] + k * dy, det[c, 1] + k * dx]),
                                            distance_upper_bound=tol_k)
                        hit = np.isfinite(dist)
                        cost = cost - hit * (max_pred_err - 0.3 * np.where(hit, dist, 0) * max_pred_err / tol_k)
                    R += [new[k] for k in r]; C += list(c); W += list(cost)
        pairs = match_sparse(R, C, W)
        used_t = {i for i, _ in pairs}
        used_d = {j for _, j in pairs}
        for i, j in pairs:
            tr = active[i]
            y, x, s, sigma = det[j]
            tr["pts"].append((f, y, x, s, sigma))
            _update_motion(tr)
            tr["miss"] = 0
        still = []
        for i, tr in enumerate(active):
            if i not in used_t:
                tr["miss"] += 1
                if tr["miss"] > max_gap:
                    done.append(tr)
                    continue
            still.append(tr)
        active = still
        for j in range(len(det)):
            if j not in used_d and det[j, 2] >= strong:
                y, x, s, sigma = det[j]
                active.append({"pts": [(f, y, x, s, sigma)], "vel": None, "acc": (0.0, 0.0),
                               "anchor": (f, y, x), "miss": 0})
    done.extend(active)
    return [np.array(t["pts"]) for t in done if len(t["pts"]) > 1]


# --------------------------------------------------------------------------- #
# Track fitting
# --------------------------------------------------------------------------- #
def line_fit(pts):
    """Fit a straight, constant-velocity line to x(t), y(t)."""
    t, y, x = pts[:, 0], pts[:, 1], pts[:, 2]
    tref = t.mean()
    tc = t - tref
    sxx = (tc * tc).sum()
    vx = (tc * (x - x.mean())).sum() / sxx
    vy = (tc * (y - y.mean())).sum() / sxx
    xr, yr = x.mean(), y.mean()
    res = np.hypot(x - (xr + vx * tc), y - (yr + vy * tc))
    n = len(t)
    rms = float(np.sqrt((res ** 2).mean()))
    sres = np.sqrt((res ** 2).sum() / (2 * (n - 2))) if n > 2 else np.nan
    return dict(vx=float(vx), vy=float(vy), speed=float(np.hypot(vx, vy)),
                speed_se=float(sres / np.sqrt(sxx)) if n > 2 else float("nan"),
                rms=rms, sres=float(sres), tref=float(tref), xr=float(xr), yr=float(yr),
                sxx=float(sxx), n=n, angle=float(np.degrees(np.arctan2(-vy, vx))))


def curve_fit(pts):
    """Fit a quadratic along the motion; return acceleration and scatter, or None for short tracks."""
    if len(pts) < 7 or pts[-1, 0] - pts[0, 0] < 8:
        return None
    L = line_fit(pts)
    t, y, x = pts[:, 0], pts[:, 1], pts[:, 2]
    tc = t - L["tref"]
    A = np.vstack([tc ** 2, tc, np.ones_like(tc)]).T
    cx, *_ = np.linalg.lstsq(A, x, rcond=None)
    cy, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = np.hypot(x - A @ cx, y - A @ cy)
    ux, uy = L["vx"] / L["speed"], L["vy"] / L["speed"]
    a_along = 2 * (cx[0] * ux + cy[0] * uy)
    a_side = 2 * (cy[0] * ux - cx[0] * uy)
    n = len(t)
    s2 = (res ** 2).sum() / (2 * (n - 3))
    cov = np.linalg.inv(A.T @ A)
    return dict(accel=float(a_along), accel_side=float(a_side), accel_se=float(2 * np.sqrt(s2 * cov[0, 0])),
                accel_mag=float(2 * np.hypot(cx[0], cy[0])), rms=float(np.sqrt((res ** 2).mean())))


def drag_rms(pts, kappa):
    """Scatter about straight flight slowed by quadratic drag of strength kappa.

    w = (exp(kappa*u) - 1)/kappa grows linearly in time for such a particle.
    """
    L = line_fit(pts)
    ux, uy = L["vx"] / L["speed"], L["vy"] / L["speed"]
    t, y, x = pts[:, 0], pts[:, 1], pts[:, 2]
    u = (x - x[0]) * ux + (y - y[0]) * uy                 # distance along the path
    side = (y - y[0]) * ux - (x - x[0]) * uy               # distance off the path
    if kappa * (u.max() - u.min()) > 5:
        return np.inf
    w = np.expm1(kappa * u) / kappa
    tc = t - t.mean()
    b = (tc * (w - w.mean())).sum() / (tc * tc).sum()
    res_w = (w - w.mean() - b * tc) * np.exp(-kappa * u)  # back to pixels
    return float(np.sqrt(((res_w ** 2) + (side - side.mean()) ** 2).mean()))


DRAG_GRID = (1 / 40000, 1 / 20000, 1 / 10000, 1 / 5000, 1 / 2500)   # 1/drag length, per px


BLUR_SPEED = 40.0   # px/frame: along the motion a fast (blurred) speck's centre is less sharp


def track_rms(pts, max_accel, kappa=0.0):
    """Scatter about the best plausible motion: straight, slowed by drag, or gently decelerating.

    Scatter along the motion counts 1 / (1 + speed / BLUR_SPEED) as much as scatter across it.
    """
    L = line_fit(pts)
    if L["speed"] > 0:
        k = 1 + L["speed"] / BLUR_SPEED
        ux, uy = L["vx"] / L["speed"], L["vy"] / L["speed"]
        u = pts[:, 2] * ux + pts[:, 1] * uy
        v = pts[:, 1] * ux - pts[:, 2] * uy
        pts = np.column_stack([pts[:, 0], v, u / k] + [pts[:, 3:]] * (pts.shape[1] > 3))
        max_accel, kappa = max_accel / k, kappa * k
        grid = tuple(g * k for g in DRAG_GRID)
    else:
        grid = DRAG_GRID
    rms = line_fit(pts)["rms"]
    c = curve_fit(pts)
    if c is not None and -max_accel <= c["accel"] <= 0.2 and abs(c["accel_side"]) <= 0.3:
        rms = min(rms, c["rms"])
    if len(pts) >= 5:
        for g in grid + ((kappa,) if kappa > 0 else ()):
            rms = min(rms, drag_rms(pts, g))
    return rms


# --------------------------------------------------------------------------- #
# Gap closing
# --------------------------------------------------------------------------- #
def close_gaps(tracklets, lits, shape, a, direction, kpre=0.0, progress=None):
    """Join tracklets of the same particle across frames where it was missed.

    A join needs the predicted position, a matching velocity, one straight line, and misses only
    where the particle could not be seen.
    """
    H, W = shape
    T = [t for t in tracklets if len(t) >= 3 and (t[:, 3] >= a.thresh).sum() >= 2]
    def state(F, frame):
        """Position and velocity of fit F at a frame, with drag if measured."""
        dt = frame - F["tref"]
        x, y, vx, vy = F["xr"] + F["vx"] * dt, F["yr"] + F["vy"] * dt, F["vx"], F["vy"]
        if kpre:
            acc = -kpre * F["speed"] ** 2
            ux, uy = F["vx"] / F["speed"], F["vy"] / F["speed"]
            x, y = x + 0.5 * acc * dt * dt * ux, y + 0.5 * acc * dt * dt * uy
            vx, vy = vx + acc * dt * ux, vy + acc * dt * uy
        return x, y, vx, vy

    for _ in range(4):
        fits = [line_fit(t) for t in T]
        starts = {}
        for j, t in enumerate(T):
            starts.setdefault(int(t[0, 0]), []).append(j)
        # tracklet start points, indexed per frame
        sidx = {f: (np.array(js), cKDTree(np.array([[T[j][0, 2], T[j][0, 1]] for j in js])))
                for f, js in starts.items()}
        cands = []
        for i, t in enumerate(T):
            if progress and (i % 500 == 0 or i == len(T) - 1):
                progress(i + 1, len(T))
            A = fits[i]
            fe = int(t[-1, 0])
            sv_a = A["speed_se"] if np.isfinite(A["speed_se"]) else 1.0
            for g in range(1, a.max_gap_close + 1):
                fs = fe + g
                if fs not in sidx:
                    continue
                px, py, _, _ = state(A, fs)
                sig = A["sres"] * np.sqrt(1 / A["n"] + (fs - A["tref"]) ** 2 / A["sxx"])
                tol = a.max_pred_err + 3 * (sig if np.isfinite(sig) else 1) + 0.03 * A["speed"] * g
                js, tree = sidx[fs]
                for j in js[tree.query_ball_point([px, py], tol)]:
                    B, tb = fits[j], T[j]
                    d = np.hypot(tb[0, 2] - px, tb[0, 1] - py)
                    sv_b = B["speed_se"] if np.isfinite(B["speed_se"]) else 1.0
                    _, _, avx, avy = state(A, B["tref"])        # A's velocity when B is seen
                    dv = np.hypot(avx - B["vx"], avy - B["vy"])
                    dv_tol = 1.0 + 3 * np.hypot(sv_a, sv_b) + 0.05 * A["speed"]
                    if dv > dv_tol:
                        continue
                    miss = 0
                    for fm in range(fe + 1, fs):
                        w = (fm - fe) / (fs - fe)
                        xm = t[-1, 2] + w * (tb[0, 2] - t[-1, 2])
                        ym = t[-1, 1] + w * (tb[0, 1] - t[-1, 1])
                        if 0 <= xm < W and 0 <= ym < H and lits[fm][int(ym) // LIT_STEP, int(xm) // LIT_STEP]:
                            miss += 1
                    if miss > a.max_lit_miss:
                        continue
                    cands.append((d / tol + dv / dv_tol + 0.05 * g + 0.3 * miss, i, j))
        if not cands:
            break
        cands.sort()
        chain_of = {i: [i] for i in range(len(T))}   # member -> its chain (shared list)
        merged = 0
        for _, i, j in cands:
            ci, cj = chain_of[i], chain_of[j]
            if ci is cj or ci[-1] != i or cj[0] != j:
                continue                           # i must be a chain tail, j a chain head
            pts = np.vstack([T[k] for k in ci + cj])
            if track_rms(pts, a.max_accel, kpre) > a.max_rms:
                continue
            ci.extend(cj)
            for k in cj:
                chain_of[k] = ci
            merged += 1
        if not merged:
            break
        seen, newT = set(), []
        for i in range(len(T)):
            c = chain_of[i]
            if id(c) in seen:
                continue
            seen.add(id(c))
            newT.append(np.vstack([T[k] for k in c]))
        T = newT
    return T


def continues_ok(tr, fit, trees, lits, shape, a, kpre=0.0, K=6, kappa_max=1 / 5000):
    """Reject tracks that end in the middle of a lit area with nothing to follow (chance alignments)."""
    if a.cont_frac <= 0:
        return True
    H, W = shape
    v = fit["speed"]
    ux, uy = fit["vx"] / v, fit["vy"] / v
    lit = miss = 0
    for k in range(1, K + 1):
        for f in (int(tr[-1, 0]) + k, int(tr[0, 0]) - k):
            if f < 0 or f >= len(lits):
                continue
            dt = f - fit["tref"]
            x, y = fit["xr"] + fit["vx"] * dt, fit["yr"] + fit["vy"] * dt
            if not (0 <= x < W and 0 <= y < H) or not lits[f][int(y) // LIT_STEP, int(x) // LIT_STEP]:
                continue
            lit += 1
            tree = trees[f]
            if tree is None:
                miss += 1
                continue
            side = a.max_pred_err + 0.3 * k
            lag = 0.5 * max(kappa_max, 1.5 * kpre) * v * v * dt * dt   # how far drag can hold it back
            reach = np.hypot(side, lag + side)
            found = False
            # drag holds the particle behind the straight-line position
            for j_ in tree.query_ball_point([y - 0.5 * lag * uy, x - 0.5 * lag * ux], reach):
                py, px = tree.data[j_]
                du = (px - x) * ux + (py - y) * uy                     # + = ahead along the motion
                dv = abs((py - y) * ux - (px - x) * uy)
                if dv <= side and -lag - side <= du <= side:
                    found = True
                    break
            miss += not found
    return not (lit >= a.cont_min_lit and miss >= a.cont_frac * lit)


def poisson_tail(m, lam):
    """P(X >= m) for a Poisson count with mean lam."""
    if m <= 0:
        return 1.0
    if lam <= 0:
        return 0.0
    from math import exp, lgamma, log
    term = exp(-lam + m * log(lam) - lgamma(m + 1))
    total, k = 0.0, m
    while term > 1e-300 and k < m + 200:
        total += term
        k += 1
        term *= lam / k
    return min(total, 1.0)


def fast_search(detections, used, lits, shape, a, direction, v_range, K=14, progress=None):
    """Find fast particles (2-3 frames per LED panel) by searching along straight lines.

    Each fast pair of strong detections seeds a line; it is kept if its hits come in runs of
    consecutive frames and chance cannot explain them.
    """
    H, W = shape
    n = len(detections)
    vlo, vhi = v_range
    free = []
    for f, d in enumerate(detections):      # detections not already used by a track
        if len(d) and used[f] is not None:
            dist, _ = used[f].query(d[:, :2], distance_upper_bound=0.75)
            d = d[~np.isfinite(dist)]
        free.append(d)
    trees = [cKDTree(d[:, :2]) if len(d) else None for d in free]
    taken = [np.zeros(len(d), bool) for d in free]
    dens = np.array([len(d) for d in free]) / float(H * W)     # detections per px^2, per frame
    cands = []
    for f in range(n - 1):
        if progress and (f % 10 == 0 or f == n - 2):
            progress(f + 2, n)
        A, B = free[f], free[f + 1]
        if not len(A) or not len(B):
            continue
        sa, sb = np.flatnonzero(A[:, 2] >= a.thresh), np.flatnonzero(B[:, 2] >= a.thresh)
        if not len(sa) or not len(sb):
            continue
        lists = cKDTree(B[sb, :2]).query_ball_point(A[sa, :2], vhi)
        lens = np.fromiter(map(len, lists), int, len(lists))
        if not lens.sum():
            continue
        ia = sa[np.repeat(np.arange(len(sa)), lens)]
        ib = sb[np.fromiter(chain.from_iterable(lists), int, lens.sum())]
        vy, vx = B[ib, 0] - A[ia, 0], B[ib, 1] - A[ia, 1]
        sp = np.hypot(vy, vx)
        ok = (sp >= vlo) & (sp <= vhi)
        if direction is not None:
            ok &= angle_diff(np.degrees(np.arctan2(-vy, vx)), direction) <= a.dir_tol
        ia, ib, vy, vx = ia[ok], ib[ok], vy[ok], vx[ok]
        if not len(ia):
            continue
        # pass 1: count hits along each seed line, batched per frame
        hits = np.zeros(len(ia), int)
        for k in range(-K, K + 1):
            t = f + k
            if t < 0 or t >= n or k in (0, 1) or trees[t] is None:
                continue
            P = np.column_stack([A[ia, 0] + vy * k, A[ia, 1] + vx * k])
            d, _ = trees[t].query(P, distance_upper_bound=a.max_pred_err + 0.25 * abs(k))
            hits += np.isfinite(d)
        # quick screen against the chance level; only survivors get the full check
        lam0 = sum(min(1.0, dens[f + k] * np.pi * (a.max_pred_err + 0.25 * abs(k)) ** 2)
                   for k in range(-K, K + 1) if 0 <= f + k < n and k not in (0, 1))
        cut = {h: poisson_tail(h, lam0) for h in np.unique(hits)}
        keep = np.array([hh >= a.min_len - 2 and cut[hh] <= 0.1 for hh in hits])
        for s_ in np.flatnonzero(keep):
            y0, x0, v_y, v_x = A[ia[s_], 0], A[ia[s_], 1], vy[s_], vx[s_]
            pts = [(f, ia[s_]), (f + 1, ib[s_])]
            for it in range(2):                       # collect, refit, collect again
                fit_t = np.array([q[0] for q in pts], float)
                fit_y = np.array([free[q[0]][q[1], 0] for q in pts])
                fit_x = np.array([free[q[0]][q[1], 1] for q in pts])
                if len(pts) > 2:
                    tc = fit_t - fit_t.mean()
                    v_y = (tc * (fit_y - fit_y.mean())).sum() / (tc * tc).sum()
                    v_x = (tc * (fit_x - fit_x.mean())).sum() / (tc * tc).sum()
                    y0 = fit_y.mean() + v_y * (f - fit_t.mean())
                    x0 = fit_x.mean() + v_x * (f - fit_t.mean())
                new = []
                for k in range(-K, K + 1):
                    t = f + k
                    if t < 0 or t >= n or trees[t] is None:
                        continue
                    py, px = y0 + v_y * k, x0 + v_x * k
                    if not (0 <= px < W and 0 <= py < H):
                        continue
                    tol = a.max_pred_err + 0.25 * abs(k) if it == 0 else 1.5 + 0.05 * abs(k)
                    d, j = trees[t].query([py, px], distance_upper_bound=tol)
                    # faint detections only count right on the line
                    if np.isfinite(d) and (free[t][j, 2] >= a.thresh or d <= 1.0):
                        new.append((t, j))
                pts = new
            if len(pts) < a.min_len:
                continue
            # need runs of consecutive frames (2-3 per LED panel), not scattered hits
            fr = np.array(sorted(t for t, _ in pts))
            runs = np.diff(np.flatnonzero(np.diff(np.r_[-10, fr, 10 ** 9]) != 1))
            if not ((runs >= 2).sum() >= 2 or runs.max() >= 4):
                continue
            tr = np.array([(t, free[t][j, 0], free[t][j, 1], free[t][j, 2], free[t][j, 3])
                           for t, j in pts])
            if (tr[:, 3] >= a.thresh).sum() < 3:
                continue
            # missed frames where the particle should have been visible
            got = set(int(t) for t in tr[:, 0])
            miss = 0
            for t in range(int(tr[0, 0]) + 1, int(tr[-1, 0])):
                if t in got:
                    continue
                py, px = y0 + v_y * (t - f), x0 + v_x * (t - f)
                if 0 <= px < W and 0 <= py < H and lits[t][int(py) // LIT_STEP, int(px) // LIT_STEP]:
                    miss += 1
            if miss > a.max_lit_miss:
                continue
            rms = track_rms(tr, a.max_accel)
            if rms > a.max_rms:
                continue
            # keep the line only if chance (local density x tolerance) cannot explain its hits
            lam = 0.0
            for k in range(-K, K + 1):
                t = f + k
                if t < 0 or t >= n or k in (0, 1) or trees[t] is None:
                    continue
                py, px = y0 + v_y * k, x0 + v_x * k
                if not (0 <= px < W and 0 <= py < H):
                    continue
                near = trees[t].query_ball_point([py, px], 25.0)
                if near:
                    sc = free[t][near, 2]
                    tol = 1.5 + 0.05 * abs(k)
                    lam += (np.sum(sc >= a.thresh) * tol ** 2 + np.sum(sc < a.thresh) * 1.0) / 25.0 ** 2
            m = len(tr) - 2                            # hits beyond the seed pair
            if poisson_tail(m, lam) > a.fast_p:
                continue
            cands.append((-len(tr), rms, [(int(t), j) for t, j in pts], tr))
    # greedy: longest, straightest first; no detection used twice
    cands.sort(key=lambda c: (c[0], c[1]))
    out = []
    for _, _, pts, tr in cands:
        if any(taken[t][j] for t, j in pts):
            continue
        for t, j in pts:
            taken[t][j] = True
        out.append(tr)
    return out


def filter_tracks(tracks, a, speed_range, direction, kpre=0.0):
    """Keep tracks long and straight enough to be one particle, within the speed and direction limits."""
    keep = []
    for tr in tracks:
        n, n_strong = len(tr), int((tr[:, 3] >= a.thresh).sum())
        if n < 3:
            continue
        rms = track_rms(tr, a.max_accel, kpre)
        if n >= a.min_len:
            if n_strong < 3 or rms > a.max_rms:
                continue
        elif a.short_score <= 0 or tr[:, 3].min() < a.short_score or rms > a.short_rms:
            continue
        fit = line_fit(tr)
        if not (speed_range[0] <= fit["speed"] <= speed_range[1]):
            continue
        if direction is not None and angle_diff(fit["angle"], direction) > a.dir_tol:
            continue
        keep.append((tr, fit))
    return keep


# --------------------------------------------------------------------------- #
# Drag and launch
# --------------------------------------------------------------------------- #
def estimate_drag(kept):
    """Estimate the drag constant kappa (1/drag length) from the deceleration of long tracks."""
    k, w, acc = [], [], []
    for tr, fit in kept:
        c = curve_fit(tr)
        if c is None or not np.isfinite(c["accel_se"]) or c["accel_se"] <= 0:
            continue
        v2 = fit["speed"] ** 2
        k.append(-c["accel"] / v2)
        w.append((v2 / c["accel_se"]) ** 2)
        acc.append(c["accel"])
    if len(k) < 3:
        return dict(kappa=0.0, kappa_se=float("nan"), n=len(k), accel=float("nan"))
    k, w = np.array(k), np.array(w)
    km = float((k * w).sum() / w.sum())
    # spread between tracks widens the uncertainty
    chi2 = float((w * (k - km) ** 2).sum() / max(len(k) - 1, 1))
    se = float(np.sqrt(max(chi2, 1.0) / w.sum()))
    return dict(kappa=km, kappa_se=se, n=len(k), accel=float(np.median(acc)))


def launch(fit, first_frame, source_x, kappa, kappa_se):
    """Extrapolate a track back to the source line: launch frame, launch speed and its error."""
    nan = dict(launch_frame=np.nan, launch_speed=np.nan, launch_speed_se=np.nan,
               path=np.nan, source_y=np.nan)
    vx, vy, v = fit["vx"], fit["vy"], fit["speed"]
    if v <= 0 or abs(vx) < 0.2 * v:
        return nan
    x1 = fit["xr"] + vx * (first_frame - fit["tref"])
    y1 = fit["yr"] + vy * (first_frame - fit["tref"])
    s = (x1 - source_x) / (vx / v)          # path length back to the source
    if s < 0:
        return nan
    kap = max(kappa, 0.0)                   # drag can only slow particles down
    v1 = v * np.exp(kap * v * (fit["tref"] - first_frame))   # speed at the first point
    v0 = v1 * np.exp(kap * s)
    tau = s / v1 if kap * s < 1e-6 else (1 - np.exp(-kap * s)) / (kap * v1)
    ks = kappa_se if np.isfinite(kappa_se) else 0.0
    se = np.hypot(np.exp(kap * s) * fit["speed_se"], v0 * s * ks)
    return dict(launch_frame=first_frame - tau, launch_speed=v0, launch_speed_se=se,
                path=s, source_y=y1 - vy * (x1 - source_x) / vx)


def merge_by_launch(kept, a, kappa, kappa_se, max_dt=1.5, max_dy=4.0, max_dv=0.04):
    """Merge pieces of the same particle: same launch time, height and speed, no overlap in time."""
    for _ in range(3):
        order = sorted(range(len(kept)), key=lambda i: np.nan_to_num(kept[i][1]["launch_frame"], nan=1e9))
        gone, merged = set(), 0
        for ii, i in enumerate(order):
            if i in gone or not np.isfinite(kept[i][1]["launch_frame"]):
                continue
            for j in order[ii + 1:]:
                if j in gone:
                    continue
                fi, fj = kept[i][1], kept[j][1]
                if not np.isfinite(fj["launch_frame"]) or fj["launch_frame"] - fi["launch_frame"] > max_dt:
                    break
                ti, tj = kept[i][0], kept[j][0]
                if not (ti[-1, 0] < tj[0, 0] or tj[-1, 0] < ti[0, 0]):
                    continue                                       # overlap in time: two particles
                if abs(fi["source_y"] - fj["source_y"]) > max_dy:
                    continue
                if abs(fi["launch_speed"] - fj["launch_speed"]) > max_dv * fi["launch_speed"] + 0.5:
                    continue
                pts = np.vstack(sorted([ti, tj], key=lambda t: t[0, 0]))
                if track_rms(pts, a.max_accel, kappa) > a.max_rms:
                    continue
                fit = line_fit(pts)
                fit.update(launch(fit, pts[0, 0], a.source_x, kappa, kappa_se))
                kept[i] = (pts, fit)
                gone.add(j)
                merged += 1
        kept = [k for n, k in enumerate(kept) if n not in gone]
        if not merged:
            break
    return kept


def flag_outliers(launch_frames, launch_speeds, k=10, z_max=4.0):
    """Flag launch speeds that disagree with particles launched at about the same time."""
    t, v = np.asarray(launch_frames, float), np.asarray(launch_speeds, float)
    out = np.zeros(len(t), bool)
    ok = np.isfinite(t) & np.isfinite(v)
    idx = np.flatnonzero(ok)
    if len(idx) < 5:
        return out
    for i in idx:
        others = idx[idx != i]
        near = others[np.argsort(np.abs(t[others] - t[i]))[:k]]
        med = np.median(v[near])
        scale = max(1.4826 * np.median(np.abs(v[near] - med)), 0.05 * med, 1.0)
        out[i] = abs(v[i] - med) / scale > z_max
    return out


def chance_score(tr, trees, tol, R=25.0):
    """log10 of the chance that random specks (at the local density) give the track's points after the first two."""
    s = 0.0
    for q in tr[2:]:
        t = trees[int(q[0])]
        n = len(t.query_ball_point(q[1:3], R)) - 1 if t is not None else 0
        s += np.log10(max(-np.expm1(-n * (tol / R) ** 2), 1e-6))
    return s


def core_band(kept, margin, min_pts=8):
    """Height range at the source line that long tracks come from (the core), widened by margin."""
    ys = np.array([f["source_y"] for t, f in kept if len(t) >= min_pts and np.isfinite(f["source_y"])])
    if len(ys) < 10:
        return None
    lo, hi = np.percentile(ys, [2, 98])
    pad = margin * (hi - lo) + 10.0
    return lo - pad, hi + pad


def flag_isolated(launch_frames, gap, min_others=2):
    """Flag launches with fewer than min_others other particles launched within gap frames."""
    t = np.asarray(launch_frames, float)
    out = np.zeros(len(t), bool)
    ok = np.flatnonzero(np.isfinite(t))
    if gap <= 0 or len(ok) < 5:
        return out
    for i in ok:
        out[i] = (np.abs(t[ok[ok != i]] - t[i]) <= gap).sum() < min_others
    return out


def first_wave(launch_frames, n_first, min_size=3, gap=8.0, end=None):
    """Indices of the particles launched before the first clear pause (or up to `end`)."""
    t = np.asarray(launch_frames, float)
    idx = np.arange(len(t))
    if len(t) == 0:
        return idx
    if end is not None:
        return idx[t <= end][:n_first]
    if len(t) <= min_size:
        return idx
    K = min(len(t), 60)
    thr = max(gap, 4 * float(np.median(np.diff(t[:K]))))
    start = 0
    while start + min_size < len(t):           # drop isolated early launches
        d = np.diff(t[start:start + min_size])
        big = np.flatnonzero(d > thr)
        if not len(big):
            break
        start += big[-1] + 1
    d = np.diff(t[start:start + K])
    cand = np.arange(min_size - 1, len(d))       # pause after at least min_size launches
    if len(cand):
        k = cand[np.argmax(d[cand])]
        if d[k] > thr:
            return idx[start:start + k + 1][:n_first]
    return idx[start:start + n_first]


# --------------------------------------------------------------------------- #
# Whole analysis
# --------------------------------------------------------------------------- #
def step_names(a):
    """Names of all progress steps, in order."""
    track = ["tracking", "joining pieces"] + (["fast-particle search"] if a.fast_max > 0 else [])
    names = ["loading video", "detecting"] + track
    if not a.no_null:
        names += ["null test: " + x for x in track]
    names += ["launch speeds", "writing report"]
    if not a.no_plots:
        names.append("plots")
    if a.save_video:
        names.append("video")
    return names


def select_size_headlines(kept, n_first):
    """Select up to n_first eligible particles independently for each strict size band."""
    selected = {}
    for band in ("small", "large"):
        eligible = [
            i for i, (_, fit) in enumerate(kept)
            if not fit.get("outlier")
            and fit.get("size_band") == band
            and np.isfinite(fit.get("launch_frame", np.nan))
            and np.isfinite(fit.get("launch_speed", np.nan))
        ]
        eligible.sort(key=lambda i: kept[i][1]["launch_frame"])
        selected[band] = np.asarray(eligible[:n_first], dtype=int)
    return selected


def select_first_wave_by_size(kept, wave):
    """Select all eligible size-class particles launched by the detected first-wave end."""
    wave_frames = [
        kept[int(i)][1]["launch_frame"] for i in wave
        if np.isfinite(kept[int(i)][1].get("launch_frame", np.nan))
    ]
    wave_end = max(wave_frames) if wave_frames else None
    selected = {}
    for band in ("small", "large"):
        eligible = [
            i for i, (_, fit) in enumerate(kept)
            if wave_end is not None
            and not fit.get("outlier")
            and fit.get("size_band") == band
            and np.isfinite(fit.get("launch_frame", np.nan))
            and np.isfinite(fit.get("launch_speed", np.nan))
            and fit["launch_frame"] <= wave_end
        ]
        selected[band] = np.asarray(eligible, dtype=int)
    return wave_end, selected


def expand_time_window(start, end, scale=COLLEAGUE_WINDOW_SCALE):
    """Expand a time window by scale while preserving its midpoint."""
    if not np.isfinite(start) or not np.isfinite(end) or end < start:
        raise ValueError("time window must have finite endpoints with end >= start")
    margin = (end - start) * (scale - 1) / 2
    return start - margin, end + margin


def select_observed_window_by_size(kept, start_frame, end_frame, frame_offset=0):
    """Select accepted size-class tracks with an observed point in an absolute-frame window."""
    selected = {}
    for band in ("small", "large"):
        selected[band] = np.asarray([
            i for i, (track, fit) in enumerate(kept)
            if not fit.get("outlier")
            and fit.get("size_band") == band
            and np.isfinite(fit.get("launch_speed", np.nan))
            and np.any((track[:, 0] + frame_offset >= start_frame)
                       & (track[:, 0] + frame_offset <= end_frame))
        ], dtype=int)
    return selected


def experiment_id_from_path(path):
    """Extract the experiment number from a video or workbook label."""
    match = re.search(r"exp\.?\s*(\d+)", os.path.basename(path), re.IGNORECASE)
    return int(match.group(1)) if match else None


def load_colleague_windows(path):
    """Load per-experiment observation windows from a CSV."""
    required = {"experiment_id", "start_seconds", "end_seconds"}
    windows = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("CSV needs experiment_id,start_seconds,end_seconds columns")
        for line, row in enumerate(reader, 2):
            try:
                exp_id = int(row["experiment_id"])
                start = float(row["start_seconds"])
                end = float(row["end_seconds"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid window on line {line}") from exc
            if not np.isfinite(start) or not np.isfinite(end) or end < start:
                raise ValueError(f"invalid time range on line {line}: end must be >= start")
            if exp_id in windows:
                raise ValueError(f"duplicate experiment_id {exp_id} on line {line}")
            windows[exp_id] = (start, end)
    return windows


def analyze(raw, a, quiet=False, steps=None):
    """Run detection, tracking and launch extrapolation; return everything the outputs need."""
    say = (lambda *s: None) if quiet else print
    steps = steps or Steps(step_names(a), quiet)
    sample = raw[::max(1, len(raw) // 20)]
    bright = float(np.percentile(sample, 99.9))
    if a.black is None:
        a.black = float(np.percentile(sample, 0.1))
    lit_level = a.min_bg * (bright - a.black)
    detections, bm, lits = process(raw, a, lit_level, quiet, steps.bar("detecting"),
                                   parallel=getattr(a, "parallel", False))
    nd = [int((d[:, 2] >= a.thresh).sum()) for d in detections]
    nw = sum(len(d) for d in detections) - sum(nd)
    say(f"detect : {sum(nd)} specks ({np.mean(nd):.0f}/frame) above {a.thresh:g} sigma + {nw} weaker "
        f"(>= {a.thresh_weak:g}) for continuing tracks; backlight > {lit_level + a.black:.0f} grey levels "
        f"(black level {a.black:.0f})")

    bulk = summarise_bulk(bm)
    if bulk:
        say(f"xcorr  : speck field moves {bulk['p10']:.0f}-{bulk['p90']:.0f} px/frame (10-90%), "
            f"median {bulk['speed']:.1f}, direction {bulk['angle']:.0f} deg ({bulk['n']} frame pairs)")
    else:
        say("xcorr  : no clear bulk motion found")
    prior = motion_prior(detections, a.thresh)
    if prior:
        say(f"triplet: {prior['n']} straight 3-frame triplets at {prior['angle']:.0f} deg "
            f"({prior['n_opp']} the opposite way), speeds {prior['p02']:.0f}-{prior['p98']:.0f} px/frame "
            f"(2-98%), median {prior['median']:.0f}")
    direction, vmin, vmax = a.direction, a.min_speed, a.max_speed
    dir_tol = a.dir_tol
    if prior and not a.no_prior and prior["n"] >= 10 and prior["n"] >= 3 * prior["n_opp"]:
        direction = prior["angle"] if direction is None else direction
        vmin = 0.6 * prior["p02"] if vmin is None else vmin
        vmax = 1.3 * prior["p98"] + 3 if vmax is None else vmax
    elif bulk and not a.no_prior:
        direction = bulk["angle"] if direction is None else direction
        if bulk["n"] >= 15:
            vmin = 0.5 * bulk["p10"] if vmin is None else vmin
            vmax = 1.4 * bulk["p90"] if vmax is None else vmax
        else:
            say(f"note   : only {bulk['n']} frame pairs to estimate the speed range - searching "
                f"5-80 px/frame (a longer frame range gives a better estimate)")
            vmin = 5.0 if vmin is None else vmin
            vmax = 80.0 if vmax is None else vmax
            dir_tol = max(dir_tol, 40.0)
    # build with a low fixed limit so no fast particle is lost; keep with the data-based one
    v_acc = max(vmin, 3.0) if vmin is not None else 3.0
    vmin = a.min_speed if a.min_speed is not None else 3.0
    vmax = 80.0 if vmax is None else vmax
    a.dir_tol = dir_tol
    dir_txt = f"{direction:.0f} +- {dir_tol:.0f} deg" if direction is not None else "any direction"
    say(f"search : {vmin:.1f}-{vmax:.1f} px/frame (tracks kept from {v_acc:.1f}), {dir_txt}")

    trees = [cKDTree(d[:, :2]) if len(d) else None for d in detections]

    import time
    clock = [time.time()]

    def lap():
        t, clock[0] = time.time() - clock[0], time.time()
        return f"{t:.0f} s"

    def run(direc, tag=""):
        tl = link(detections, (vmin, vmax), direc, dir_tol, a.max_pred_err, a.max_gap, a.thresh,
                  steps.bar(f"{tag}tracking"))
        n_tl = sum(len(t) >= 3 for t in tl)
        # drag from the tracklets lets joining and the shape test follow slowing particles
        d0 = estimate_drag([(t, line_fit(t)) for t in tl if len(t) >= 7])
        kpre = d0["kappa"] if np.isfinite(d0["kappa_se"]) and d0["kappa"] > 2 * d0["kappa_se"] else 0.0
        tr = close_gaps(tl, lits, raw.shape[1:], a, direc, kpre, steps.bar(f"{tag}joining pieces", "pieces")) \
            if a.max_gap_close > 0 else tl
        kept_ = filter_tracks(tr, a, (v_acc, vmax), direc, kpre)
        kept_ = [(t, f) for t, f in kept_ if continues_ok(t, f, trees, lits, raw.shape[1:], a, kpre)]
        if a.fast_max > 0:
            # fast particles: too few frames per LED panel for the tracker above
            used = [[] for _ in detections]
            for t_, _ in kept_:
                for q in t_:
                    used[int(q[0])].append((q[1], q[2]))
            used = [cKDTree(np.array(u)) if u else None for u in used]
            ft = fast_search(detections, used, lits, raw.shape[1:], a, direc,
                             (max(a.fast_min, v_acc), a.fast_max), progress=steps.bar(f"{tag}fast-particle search"))
            fk = filter_tracks(ft, a, (max(a.fast_min, v_acc), a.fast_max), direc, kpre)
            fk = [(t, f) for t, f in fk if continues_ok(t, f, trees, lits, raw.shape[1:], a, kpre)]
            for _, f_ in fk:
                f_["fast"] = True
            kept_ = kept_ + fk
        return kept_, n_tl

    kept, n_tl = run(direction)
    is_short = lambda tr: len(tr) < a.min_len
    n_short = sum(is_short(t) for t, _ in kept)
    n_fast = sum(bool(f.get("fast")) for _, f in kept)
    say(f"tracks : {n_tl} tracklets -> {len(kept)} particles ({len(kept) - n_short} with >= {a.min_len} points, "
        f"{n_short} short; {n_fast} found by the fast-particle line search)")
    null = null_short = None
    short_dropped = False
    chance_cut, chance_src = a.chance_cut, "--chance-cut"
    if direction is not None and not a.no_null:
        nk = run((direction + 180) % 360, "null test: ")[0]
        if a.chance_cut is None:
            ns = np.sort([chance_score(t, trees, a.max_pred_err) for t, _ in nk if len(t) >= a.min_len])
            if len(ns):
                # beat ~95% of the tracks chance made here (one odd extreme does not set the bar)
                chance_cut = min(float(ns[len(ns) // 20]), -2.0)
                chance_src = f"null test, {len(ns)} chance tracks"
        null_short = sum(is_short(t) for t, _ in nk)
        null = len(nk) - null_short
        say(f"null   : {null} long + {null_short} short tracks found moving the opposite way "
            f"(= expected chance tracks)")
        # keep short tracks only if chance rarely produces them here
        if n_short and null_short > max(1, a.short_null_frac * n_short):
            kept = [p for p in kept if not is_short(p[0])]
            short_dropped = True
            say(f"short  : {n_short} short tracks dropped - in this video chance makes too many of them "
                f"({null_short} the opposite way)")
        else:
            null += null_short

    if chance_cut is None:
        chance_cut, chance_src = -2.5, "default"
    say(f"chance : a track must be less likely than 10^{chance_cut:.1f} to come from random specks "
        f"({chance_src})")

    core = [None]

    def mark_and_wave(kept):
        """Sort by launch time, flag exclusions and find the first wave."""
        kept.sort(key=lambda p: (np.nan_to_num(p[1]["launch_frame"], nan=1e9), p[0][0, 0]))
        outl = flag_outliers([f["launch_frame"] for _, f in kept], [f["launch_speed"] for _, f in kept])
        iso = flag_isolated([f["launch_frame"] for _, f in kept], a.iso_gap)
        band = core_band(kept, a.core_margin) if a.core_margin >= 0 else None
        core[:] = [band]
        for (tr, fit), o, lone in zip(kept, outl, iso):
            # weak 5-point tracks do not count for the ejection velocity
            weak = len(tr) < 6 and int((tr[:, 3] >= a.thresh).sum()) < 4
            fit["chance"] = chance_score(tr, trees, a.max_pred_err)
            chance = fit["chance"] > chance_cut
            sy = fit["source_y"]
            away = band is not None and np.isfinite(sy) and not band[0] <= sy <= band[1]
            fit["outlier"] = bool(o) or weak or chance or away or bool(lone)
            fit["why"] = ("not from the core" if away else "speed unlike neighbours" if o else
                          "weak track" if weak else "could be chance" if chance else
                          "isolated launch" if lone else "")
        # numbering: counted particles first, in launch order (#0 = first out), then the ones left out
        kept.sort(key=lambda p: (bool(p[1]["outlier"]), np.nan_to_num(p[1]["launch_frame"], nan=1e9),
                                 p[0][0, 0]))
        good = [i for i, (_, f) in enumerate(kept) if np.isfinite(f["launch_frame"]) and not f["outlier"]]
        if not good:
            return np.array([], int), outl
        # use only fast particles, so slow stragglers cannot fill the pause
        v_ref = np.median([kept[i][1]["launch_speed"] for i in good[:10]])
        fast = [i for i in good if kept[i][1]["launch_speed"] >= 0.5 * v_ref]
        w = first_wave([kept[i][1]["launch_frame"] for i in fast], max(a.n_first, 30), gap=a.wave_gap,
                       end=None if a.wave_end is None else a.wave_end - a.start)
        return np.array(fast, int)[w], outl

    prog = steps.bar("launch speeds", "stages")
    prog(0, 5)
    # 1) launches without drag: launch order and exclusions
    for tr, fit in kept:
        fit.update(launch(fit, tr[0, 0], a.source_x, 0.0, 0.0))
    mark_and_wave(kept)
    prog(1, 5)
    # 2) drag from fast particles only: small, slow ones slow down much more
    drag_all = estimate_drag(kept)
    good0 = [f for _, f in kept if np.isfinite(f["launch_frame"]) and not f["outlier"]]
    if good0:
        v_ref = np.median([f["launch_speed"] for f in good0[:a.n_first]])
        comp = [(t, f) for t, f in kept if f["speed"] >= 0.6 * v_ref]
    else:
        comp = list(kept)
    drag = estimate_drag(comp)
    drag["all"] = drag_all
    # best estimate, never negative (drag cannot speed particles up)
    drag["applied"] = bool(np.isfinite(drag["kappa_se"]) and drag["kappa"] > 0)
    kap = drag["kappa"] if drag["applied"] else 0.0
    kse = drag["kappa_se"] if np.isfinite(drag["kappa_se"]) else 0.0
    prog(2, 5)
    # 3) launches with drag, merge pieces of the same particle, final first wave
    for tr, fit in kept:
        fit.update(launch(fit, tr[0, 0], a.source_x, kap, kse))
    prog(3, 5)
    n_before = len(kept)
    kept = merge_by_launch(kept, a, kap, kse)
    prog(4, 5)
    wave, outl = mark_and_wave(kept)
    prog(5, 5)
    if len(kept) < n_before:
        say(f"merge  : {n_before - len(kept)} piece(s) joined to the same particle (same launch time, "
            f"height and speed)")
    for tr, fit in kept:
        fit["size_sigma_px"] = (refine_track_size(raw, tr, fit, a.thresh)
                                if not fit["outlier"] else None)
        fit["size_mm"] = (particle_diameter_mm(fit["size_sigma_px"], a.um_per_px)
                          if fit["size_sigma_px"] is not None else None)
        fit["size_band"] = particle_size_band(fit["size_mm"])
        fit["size_phi"] = (particle_phi(fit["size_sigma_px"], a.um_per_px)
                           if fit["size_sigma_px"] is not None else None)
    headline = np.array([i for i, (_, f) in enumerate(kept)
                         if np.isfinite(f["launch_frame"]) and not f["outlier"]][:a.n_first], int)
    headline_by_size = select_size_headlines(kept, a.n_first)
    headline_set = set(headline.tolist())
    first_by_size = {band: set(indices.tolist()) for band, indices in headline_by_size.items()}
    for i, (_, fit) in enumerate(kept):
        fit["first"] = i in headline_set
        fit["first_small"] = i in first_by_size["small"]
        fit["first_large"] = i in first_by_size["large"]
    wave_end, first_wave_by_size = select_first_wave_by_size(kept, wave)
    first_wave_by_size_set = {band: set(indices.tolist()) for band, indices in first_wave_by_size.items()}
    for i, (_, fit) in enumerate(kept):
        fit["first_wave_small"] = i in first_wave_by_size_set["small"]
        fit["first_wave_large"] = i in first_wave_by_size_set["large"]
    colleague_window_frames = getattr(a, "colleague_window_frames", None)
    colleague_window_by_size = (
        select_observed_window_by_size(kept, *colleague_window_frames, frame_offset=a.start)
        if colleague_window_frames is not None
        else {"small": np.array([], dtype=int), "large": np.array([], dtype=int)}
    )
    # drag correction size for the first particles out
    paths = [kept[i][1]["path"] for i in headline if np.isfinite(kept[i][1]["path"])]
    drag["path"] = float(np.median(paths)) if paths else float("nan")
    if np.isfinite(drag["kappa_se"]):
        # correction over the typical distance from the source, and its uncertainty
        drag["corr"] = float(np.expm1(kap * drag["path"])) if paths else 0.0
        drag["corr_se"] = float(drag["path"] * kse * np.exp(kap * drag["path"])) if paths else float("nan")
        drag["max_corr"] = float(np.expm1((kap + 2 * kse) * drag["path"])) if paths else float("nan")
        sig = drag["kappa"] / drag["kappa_se"]
        say(f"drag   : fast early particles: median acceleration {drag['accel']:+.3f} px/frame^2 from "
            f"{drag['n']} long tracks ({sig:+.1f} sigma) -> launch speeds corrected by "
            f"+{100 * drag['corr']:.1f} +- {100 * drag['corr_se']:.1f}% over the typical "
            f"{drag['path']:.0f} px from the source")
    else:
        drag["max_corr"] = float("nan")
        say(f"drag   : too few long tracks of fast early particles ({drag['n']}) to measure - "
            f"no drag correction")
    if np.isfinite(drag_all["kappa_se"]) and drag_all["kappa"] > 2 * drag_all["kappa_se"]:
        say(f"         (all particles together: drag length {1 / drag_all['kappa']:.0f} px - slower, "
            f"later ones slow down more; not used for the ejection velocity)")
    n_weak = sum(f["why"] == "weak track" for _, f in kept)
    n_iso = sum(f["why"] == "isolated launch" for _, f in kept)
    n_chance = sum(f["why"] == "could be chance" for _, f in kept)
    n_away = sum(f["why"] == "not from the core" for _, f in kept)
    if core[0] is not None:
        say(f"core   : long tracks come from heights {core[0][0]:.0f}-{core[0][1]:.0f} px at the source line "
            f"(with margin); {n_away} track(s) pointing elsewhere are left out")
    if outl.any() or n_weak or n_iso or n_chance:
        say(f"exclude: {int(outl.sum())} track(s) with a launch speed unlike their neighbours, {n_weak} weak "
            f"5-point track(s), {n_chance} that random specks could have made, {n_iso} launched with fewer "
            f"than 2 others within {a.iso_gap:g} frames - kept in the lists, left out of the "
            f"ejection-velocity averages")
    return dict(steps=steps, kept=kept, null=null, null_short=null_short, short_dropped=short_dropped,
                chance_cut=chance_cut, chance_src=chance_src, core=core[0],
                bulk=bulk, bm=bm, drag=drag, wave=wave, headline=headline,
                headline_by_size=headline_by_size, first_wave_end_frame=(
                    wave_end + a.start if wave_end is not None else None),
                first_wave_by_size=first_wave_by_size,
                colleague_window_by_size=colleague_window_by_size,
                colleague_window=getattr(a, "colleague_window_info", None),
                v_acc=v_acc,
                vmin=vmin, vmax=vmax, direction=direction, dir_txt=dir_txt,
                n_detect=sum(nd), n_tracklets=n_tl)


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
def error_budget(res, a, k_ms, idx=None, key="launch_speed"):
    """Mean speed of a group of particles with its error budget.

    Parts: statistical (SEM of the spread), drag correction (shared by all particles) and scale
    (shared by all videos of the same setup).
    """
    kept, d = res["kept"], res["drag"]
    idx = res["headline"] if idx is None else idx
    sel = [kept[i][1] for i in idx if np.isfinite(kept[i][1][key])]
    if not sel:
        return None
    v = np.array([f[key] for f in sel])
    n = len(v)
    sd = float(v.std(ddof=1)) if n > 1 else float("nan")
    stat = sd / np.sqrt(n) if n > 1 else float("nan")
    meas = float(np.sqrt(np.nansum(np.array([f["speed_se"] for f in sel]) ** 2)) / n)
    if key == "launch_speed":
        # d(mean)/d(kappa) = mean(v0 * path) for v0 = v1 * exp(kappa * path)
        path = np.array([f["path"] for f in sel])
        drag = float(np.nanmean(v * path) * d["kappa_se"]) if np.isfinite(d["kappa_se"]) else float("nan")
    else:
        drag = 0.0                                     # measured speeds need no drag correction
    rel = float(np.hypot(stat, drag if np.isfinite(drag) else 0.0))
    lf = [f["launch_frame"] for f in sel if np.isfinite(f["launch_frame"])]
    b = dict(n=n, mean=float(v.mean()), median=float(np.median(v)), sd=sd, stat=stat, meas=meas,
             drag=drag, rel=rel, key=key,
             lf0=float(min(lf)) + a.start if lf else float("nan"),
             lf1=float(max(lf)) + a.start if lf else float("nan"))
    if k_ms:
        scale = b["mean"] * k_ms * a.scale_err
        b.update(mean_ms=b["mean"] * k_ms, median_ms=b["median"] * k_ms, sd_ms=sd * k_ms, stat_ms=stat * k_ms,
                 drag_ms=drag * k_ms, rel_ms=rel * k_ms, scale_ms=scale,
                 total_ms=float(np.hypot(rel * k_ms, scale)))
    return b


def budget_lines(b, a, k_ms, title=None):
    """Format an error budget as report lines."""
    if b is None:
        return [f"{title}: no eligible particles"] if title else ["no eligible particles"]
    num = lambda v, k=1.0: "not measured" if not np.isfinite(v) else f"{v * k:.2f}"
    row = lambda label, px, ms="": f"    {label:<54s}{px:>10s}{ms:>10s}"
    title = title or f"EJECTION VELOCITY (first {b['n']} out, launched frames {b['lf0']:.0f}-{b['lf1']:.0f})"
    L = [f"{title}  =  {b['mean']:.2f} px/frame" + (f"  =  {b['mean_ms']:.1f} m/s" if k_ms else ""), "",
         row("error budget (1 sigma)", "px/frame", "m/s" if k_ms else ""),
         row(f"statistical: spread of the {b['n']} particles (SEM)", num(b["stat"]),
             num(b["stat_ms"]) if k_ms else ""),
         row("drag correction (shared by all particles)",
             num(b["drag"]) if b["key"] == "launch_speed" else "-",
             (num(b["drag_ms"]) if b["key"] == "launch_speed" else "-") if k_ms else "")]
    if k_ms:
        total_err = num(b["total_ms"])
        same_setup_err = num(b["rel_ms"])
        L += [row(f"scale {a.um_per_px:g} um/px +-{100 * a.scale_err:g}% (shared by all videos)", "-",
                  num(b["scale_ms"])),
              "    " + "-" * 74,
              row("total", "", total_err), "",
              f"  RESULT: {b['mean_ms']:.1f} +- {total_err} m/s",
              f"  compared with other videos of the same setup (the scale cancels): "
              f"{b['mean_ms']:.1f} +- {same_setup_err} m/s"]
    else:
        L += ["", f"  RESULT: {b['mean']:.2f} +- {num(b['rel'])} px/frame (give --um-per-px for m/s)"]
    L.append(f"  median {b['median']:.2f} px/frame" + (f" = {b['median_ms']:.1f} m/s" if k_ms else "")
             + f"; spread between particles SD {num(b['sd'])} px/frame. Each particle's own measurement")
    L.append(f"  error (~{b['meas'] * np.sqrt(b['n']):.2f} px/frame) is small and already part of that spread.")
    return L


def write_budget_csv(b, res, a, out, fps, k_ms, end):
    """Write the ejection velocity and its errors as one CSV row (and append to --append-to)."""
    def budget_fields(prefix):
        return [f"{prefix}_{name}" for name in (
            "n", "launched_frames", "ejection_px_per_frame", "stat_px_per_frame", "drag_px_per_frame",
            "ejection_m_per_s", "stat_m_per_s", "drag_m_per_s", "scale_m_per_s", "total_m_per_s",
            "same_setup_err_m_per_s", "median_m_per_s", "sd_m_per_s")]

    cols = ["video", "frames", "fps", "um_per_px", "scale_err", "n_first_per_size",
            "first_wave_end_frame", "colleague_window_start_s", "colleague_window_end_s",
            "colleague_window_1_5x_start_s", "colleague_window_1_5x_end_s",
            *budget_fields("small"), *budget_fields("large"),
            *budget_fields("first_wave_small"), *budget_fields("first_wave_large"),
            *budget_fields("colleague_window_small"), *budget_fields("colleague_window_large"),
            "all_size_first_n", "all_size_first_launched_frames",
            "all_size_first_ejection_px_per_frame", "all_size_first_stat_px_per_frame",
            "all_size_first_drag_px_per_frame", "all_size_first_ejection_m_per_s",
            "all_size_first_stat_m_per_s", "all_size_first_drag_m_per_s",
            "all_size_first_scale_m_per_s", "all_size_first_total_m_per_s",
            "all_size_first_same_setup_err_m_per_s", "all_size_first_median_m_per_s",
            "all_size_first_sd_m_per_s",
            "all_n", "all_launch_m_per_s", "all_launch_total_err_m_per_s", "all_launch_same_setup_err_m_per_s",
            "all_average_m_per_s", "all_average_total_err_m_per_s", "all_average_same_setup_err_m_per_s",
            "fastest_particle", "fastest_ejection_px_per_frame", "fastest_ejection_m_per_s",
            "slowest_particle", "slowest_ejection_px_per_frame", "slowest_ejection_m_per_s",
            "null_test_false_frac"]
    nf = (res["null"] / max(len(res["kept"]), 1)) if res["null"] is not None else float("nan")
    def values(bb):
        if bb is None:
            return [""] * 13
        f = lambda key, p=2: "" if key not in bb or not np.isfinite(bb[key]) else f"{bb[key]:.{p}f}"
        return [bb["n"], f"{bb['lf0']:.0f}-{bb['lf1']:.0f}", f("mean", 3), f("stat", 3),
                f("drag", 3), f("mean_ms"), f("stat_ms"), f("drag_ms"), f("scale_ms"),
                f("total_ms"), f("rel_ms"), f("median_ms"), f("sd_ms")]

    budgets_by_size = res.get("budget_by_size", {})
    first_wave_budgets = res.get("budget_first_wave_by_size", {})
    colleague_budgets = res.get("budget_colleague_window_by_size", {})
    colleague_window = res.get("colleague_window")
    wave_end = res.get("first_wave_end_frame")
    colleague_window_fields = (
        [""] * 4 if colleague_window is None else [
            f"{colleague_window['start_s']:.6f}", f"{colleague_window['end_s']:.6f}",
            f"{colleague_window['expanded_start_s']:.6f}",
            f"{colleague_window['expanded_end_s']:.6f}",
        ]
    )
    row = [os.path.basename(a.video), f"{a.start}-{end - 1}", f"{fps:g}", a.um_per_px or "", a.scale_err,
           a.n_first, "" if wave_end is None else f"{wave_end:.2f}",
           *colleague_window_fields,
           *values(budgets_by_size.get("small")), *values(budgets_by_size.get("large")),
           *values(first_wave_budgets.get("small")), *values(first_wave_budgets.get("large")),
           *values(colleague_budgets.get("small")), *values(colleague_budgets.get("large")),
           *values(b)]
    bl, ba = res.get("budget_all_launch"), res.get("budget_all_avg")
    h = lambda bb, key: "" if (bb is None or key not in bb or not np.isfinite(bb[key])) else f"{bb[key]:.2f}"
    row += ["" if ba is None else ba["n"], h(bl, "mean_ms"), h(bl, "total_ms"), h(bl, "rel_ms"),
            h(ba, "mean_ms"), h(ba, "total_ms"), h(ba, "rel_ms")]
    ext = res.get("extremes")
    for key in ("fastest", "slowest"):
        if ext:
            v = res["kept"][ext[key]][1]["launch_speed"]
            row += [ext[key], f"{v:.3f}", f"{v * k_ms:.2f}" if k_ms else ""]
        else:
            row += ["", "", ""]
    row.append(f"{nf:.3f}")
    with open(os.path.join(out, "ejection_velocity.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerow(row)
    if a.append_to:
        new = not os.path.exists(a.append_to)
        if not new:
            with open(a.append_to, newline="") as fh:
                existing_cols = next(csv.reader(fh), [])
            if existing_cols != cols:
                raise ValueError(
                    f"--append-to file has an incompatible header: {a.append_to}. "
                    "Use a new file for the size-specific ejection-velocity format."
                )
        with open(a.append_to, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(cols)
            w.writerow(row)


def velocity_size_time_bins(kept, first, step):
    """Group accepted, sized tracks by half-Phi class and launch-time interval."""
    groups = {}
    for k, (_, fit) in enumerate(kept):
        phi = fit.get("size_phi")
        launch_frame = fit.get("launch_frame")
        speed = fit.get("launch_speed")
        if (fit.get("outlier") or phi is None or not np.isfinite(launch_frame)
                or not np.isfinite(speed)):
            continue
        absolute_frame = launch_frame + first
        start = int(np.floor(absolute_frame / step) * step)
        groups.setdefault((phi, start), []).append((k, absolute_frame, speed, fit["launch_speed_se"]))

    rows = []
    for (phi, start), particles in sorted(groups.items()):
        fastest = max(particles, key=lambda p: p[2])
        rows.append(dict(size_phi=phi, launch_start_frame=start, launch_end_frame=start + step,
                         n=len(particles), median_px_frame=float(np.median([p[2] for p in particles])),
                         fastest_px_frame=float(fastest[2]), fastest_se_px_frame=float(fastest[3]),
                         fastest_track=fastest[0], fastest_launch_frame=float(fastest[1])))
    return rows


def write_outputs(res, a, out, first, fps, k_ms, end):
    """Write tracks.csv, summary.csv, xcorr_timeline.csv and report.txt; return the report text."""
    kept, bulk, bm, wave = res["kept"], res["bulk"], res["bm"], res["wave"]
    with open(os.path.join(out, "tracks.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["track", "frame", "time_us", "x_px", "y_px", "score", "detection_sigma_px"])
        for k, (tr, _) in enumerate(kept):
            for f, y, x, s, sigma in tr:
                w.writerow([k, int(f) + first, f"{(f + first) / fps * 1e6:.1f}",
                            f"{x:.2f}", f"{y:.2f}", f"{s:.1f}", f"{sigma:.2f}"])
    fmt = lambda v, p=3: "" if not np.isfinite(v) else f"{v:.{p}f}"
    with open(os.path.join(out, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["track", "first_all_size_n", "first_small_n", "first_large_n", "first_wave",
                    "first_wave_small_n", "first_wave_large_n",
                    "colleague_window_small_n", "colleague_window_large_n", "outlier",
                    "launch_frame", "launch_time_us", "launch_speed_px_per_frame",
                    "launch_speed_se_px_per_frame", "launch_speed_m_per_s", "source_y_px", "path_from_source_px",
                    "first_frame", "last_frame", "n_points", "size_sigma_px", "size_mm", "size_band", "size_phi",
                    "x_start_px", "y_start_px",
                    "vx_px_per_frame", "vy_px_per_frame", "speed_px_per_frame", "speed_se_px_per_frame",
                    "speed_px_per_s", "speed_m_per_s", "angle_deg", "rms_residual_px"])
        wset = set(int(i) for i in wave)
        hset = set(int(i) for i in res["headline"])
        small_set = set(res.get("headline_by_size", {}).get("small", []))
        large_set = set(res.get("headline_by_size", {}).get("large", []))
        first_wave_small_set = set(res.get("first_wave_by_size", {}).get("small", []))
        first_wave_large_set = set(res.get("first_wave_by_size", {}).get("large", []))
        colleague_window_small_set = set(res.get("colleague_window_by_size", {}).get("small", []))
        colleague_window_large_set = set(res.get("colleague_window_by_size", {}).get("large", []))
        colleague_window_active = res.get("colleague_window") is not None
        for k, (tr, fit) in enumerate(kept):
            lfr = fit["launch_frame"] + first
            w.writerow([k, int(k in hset), int(k in small_set), int(k in large_set), int(k in wset),
                        int(k in first_wave_small_set), int(k in first_wave_large_set),
                        int(k in colleague_window_small_set) if colleague_window_active else "",
                        int(k in colleague_window_large_set) if colleague_window_active else "",
                        int(bool(fit.get("outlier"))), fmt(lfr, 2), fmt(lfr / fps * 1e6, 1), fmt(fit["launch_speed"]),
                        fmt(fit["launch_speed_se"]), fmt(fit["launch_speed"] * k_ms, 2) if k_ms else "",
                        fmt(fit["source_y"], 1), fmt(fit["path"], 1),
                        int(tr[0, 0]) + first, int(tr[-1, 0]) + first, len(tr),
                        fmt(fit["size_sigma_px"], 2) if fit.get("size_sigma_px") is not None else "",
                        fmt(fit["size_mm"], 3) if fit.get("size_mm") is not None else "",
                        fit.get("size_band") or "",
                        fmt(fit["size_phi"], 1) if fit["size_phi"] is not None else "",
                        f"{tr[0, 2]:.1f}", f"{tr[0, 1]:.1f}", f"{fit['vx']:.3f}", f"{fit['vy']:.3f}",
                        f"{fit['speed']:.3f}", fmt(fit["speed_se"]), f"{fit['speed'] * fps:.1f}",
                        f"{fit['speed'] * k_ms:.2f}" if k_ms else "", f"{fit['angle']:.1f}",
                        f"{fit['rms']:.2f}"])
    with open(os.path.join(out, "xcorr_timeline.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "dx_px_per_frame", "dy_px_per_frame", "speed_px_per_frame", "corr_peak"])
        for f, (dx, dy, r) in enumerate(bm):
            if f:
                w.writerow([f + first, dx, dy, f"{np.hypot(dx, dy):.1f}", f"{r:.3f}"])

    def stats(idx, label, key):
        sel = [kept[i] for i in idx if np.isfinite(kept[i][1][key])]
        if not sel:
            return [f"{label}: no tracks"]
        sp = np.array([fit[key] for _, fit in sel])
        sd = sp.std(ddof=1) if len(sp) > 1 else 0.0
        sem = sd / np.sqrt(len(sp))
        lf = np.array([fit["launch_frame"] for _, fit in sel]) + first
        when = (f"launched frames {np.nanmin(lf):.0f}-{np.nanmax(lf):.0f}" if np.isfinite(lf).any()
                else f"seen frames {int(min(t[0, 0] for t, _ in sel)) + first}-"
                     f"{int(max(t[-1, 0] for t, _ in sel)) + first}")
        l = [f"{label}  (n={len(sel)}, {when})",
             f"  mean   : {sp.mean():6.2f} px/frame = {sp.mean() * fps:9.0f} px/s"
             + (f" = {sp.mean() * k_ms:7.1f} m/s" if k_ms else "")
             + f"   SD {sd:.2f}, SEM {sem:.2f} px/frame"
             + (f"  (SD {sd * k_ms:.1f}, SEM {sem * k_ms:.1f} m/s)" if k_ms else ""),
             f"  median : {np.median(sp):6.2f} px/frame" + (f" = {np.median(sp) * k_ms:.1f} m/s" if k_ms else "")
             + f"   range {sp.min():.2f} - {sp.max():.2f} px/frame"]
        return l

    n = len(kept)
    calibration = getattr(a, "auto_calibration", None)
    scale_text = (f"{a.um_per_px:.1f} um/px" if getattr(a, "scale_auto", False) else
                  f"{a.um_per_px:g} um/px") if a.um_per_px else "not given (px only)"
    if a.um_per_px and getattr(a, "scale_auto", False) and calibration:
        scale_text += (f" (auto from {SOURCE_HOLE_DIAMETER_MM:g} mm hole, "
                       f"major diameter {calibration['major_diameter_px']:.1f} px, "
                       f"gamma {calibration['gamma']:g})")
    elif a.um_per_px:
        scale_text += " (manual)"
    source_value = f"{a.source_x:.1f}" if getattr(a, "source_auto", False) else f"{a.source_x:g}"
    source_text = f"x = {source_value} px"
    if getattr(a, "source_auto", False):
        source_text += " (auto-detected hole center)"
    else:
        source_text += " (manual)"
    parallel_text = (f"{PARALLEL_WORKERS} frame-detection threads" if getattr(a, "parallel", False)
                     else "off")
    lines = [f"file    : {a.video}",
             f"fps     : {fps:g}",
             f"scale   : {scale_text}",
             f"parallel: {parallel_text}",
             f"frames  : {first}..{end - 1}",
             f"source  : {source_text}",
             *([f"hole    : center = ({calibration['source_x']:.1f}, {calibration['source_y']:.1f}) px; "
                f"major diameter = {calibration['major_diameter_px']:.1f} px"] if calibration else []),
             f"search  : {res['vmin']:.1f}-{res['vmax']:.1f} px/frame (tracks kept from {res['v_acc']:.1f}), "
             f"{res['dir_txt']}", "",
             "=" * 78,
             "INITIAL EJECTION VELOCITIES - launch speed of particles from the core", "=" * 78]
    good = [i for i, (_, f) in enumerate(kept) if not f.get("outlier")]
    b = res.get("budget")
    lines += ["", f"OFFICIAL SIZE-SPECIFIC RESULTS: first up to {a.n_first} eligible particles in each class", ""]
    for band, label in (("small", "SMALL (<1 mm)"), ("large", "LARGE (>2 mm)")):
        lines += budget_lines(res.get("budget_by_size", {}).get(band), a, k_ms,
                             f"{label} initial ejection velocity")
        lines.append("")
    wave_end = res.get("first_wave_end_frame")
    if wave_end is None:
        lines += ["FIRST-WAVE-BOUNDED SIZE-SPECIFIC RESULTS: no detected first-wave endpoint", ""]
    else:
        lines += [f"FIRST-WAVE-BOUNDED SIZE-SPECIFIC RESULTS: all eligible launches through "
                  f"absolute frame {wave_end:.2f} (boundary from fast first-wave tracks)", ""]
        for band, label in (("small", "SMALL (<1 mm)"), ("large", "LARGE (>2 mm)")):
            lines += budget_lines(res.get("budget_first_wave_by_size", {}).get(band), a, k_ms,
                                  f"{label} first-wave-bounded ejection velocity")
            lines.append("")
    colleague_window = res.get("colleague_window")
    if colleague_window is not None:
        lines += [
            "COLLEAGUE-OBSERVATION-WINDOW COMPARISON: separate, not a replacement for the headlines",
            f"  source window {colleague_window['start_s']:.6f}-{colleague_window['end_s']:.6f} s; "
            f"expanded to {colleague_window['expanded_start_s']:.6f}-"
            f"{colleague_window['expanded_end_s']:.6f} s (total width x{COLLEAGUE_WINDOW_SCALE:g})",
            "  includes accepted tracks with at least one observed point inside the expanded window; "
            "selection uses observed frames, not extrapolated launch times.", "",
        ]
        for band, label in (("small", "SMALL (<1 mm)"), ("large", "LARGE (>2 mm)")):
            lines += budget_lines(res.get("budget_colleague_window_by_size", {}).get(band), a, k_ms,
                                  f"{label} colleague-window ejection velocity")
            lines.append("")
    elif getattr(a, "colleague_windows_csv", None):
        lines += ["COLLEAGUE-OBSERVATION-WINDOW COMPARISON: no source interval for this experiment", ""]
    lines += ["SECONDARY ALL-SIZE COMPARISON: first up to "
             f"{a.n_first} eligible particles overall (includes any particle size)", ""]
    lines += budget_lines(b, a, k_ms, "All-size first-N initial ejection velocity (secondary)")
    good_all = good
    if a.avg_until is not None:     # only particles launched up to this frame count as ejecta
        good_all = [i for i in good if np.isfinite(kept[i][1]["launch_frame"])
                    and kept[i][1]["launch_frame"] + first <= a.avg_until]
    goodl = [i for i in good_all if np.isfinite(kept[i][1]["launch_speed"])]
    if goodl:
        res["extremes"] = dict(fastest=max(goodl, key=lambda i: kept[i][1]["launch_speed"]),
                               slowest=min(goodl, key=lambda i: kept[i][1]["launch_speed"]))
    bl = error_budget(res, a, k_ms, goodl, "launch_speed")
    bm_ = error_budget(res, a, k_ms, good_all, "speed")
    lines += ["", "-" * 78,
              f"ALL PARTICLES COMBINED ({len(good_all)} particles in frames {first}-{end - 1}"
              + (f", launched up to frame {a.avg_until:g}" if a.avg_until is not None else "") + ")",
              "This depends on which particles are included: particles launched later are slower (table",
              "below). --avg-until FRAME limits it to particles launched up to that frame.", "-" * 78, ""]
    lines += budget_lines(bl, a, k_ms, f"EJECTION (LAUNCH) VELOCITY, mean of all {len(goodl)} particles")
    lines.append("")
    lines += budget_lines(bm_, a, k_ms, f"AVERAGE VELOCITY (measured along each track), mean of all {len(good_all)} particles")
    ext = res.get("extremes")
    if ext:
        lines.append("")
        for name, k in (("FASTEST", ext["fastest"]), ("SLOWEST", ext["slowest"])):
            tr, fit = kept[k]
            v = (f"{fit['launch_speed'] * k_ms:.1f} +- {fit['launch_speed_se'] * k_ms:.1f} m/s, average "
                 f"{fit['speed'] * k_ms:.1f} m/s" if k_ms else
                 f"{fit['launch_speed']:.2f} +- {fit['launch_speed_se']:.2f} px/frame, average "
                 f"{fit['speed']:.2f} px/frame")
            lines.append(f"{name} PARTICLE: #{k}   ejection {v}   (launched frame "
                         f"{fit['launch_frame'] + first:.1f}, seen frames {int(tr[0, 0]) + first}-"
                         f"{int(tr[-1, 0]) + first})")
    # launch speed and average speed by launch time
    goodt = [i for i in good if np.isfinite(kept[i][1]["launch_speed"])]     # table: every particle
    lfs = np.array([kept[i][1]["launch_frame"] for i in goodt]) + first
    if len(lfs):
        step = 10 if lfs.max() - lfs.min() <= 150 else 20
        edges = np.arange(np.floor(lfs.min() / step) * step, lfs.max() + step, step)
        lines += ["", "BY LAUNCH TIME (each particle once; mean +- SEM)", "",
                  f"    launched frames      n     ejection (launch) velocity       average velocity",
                  f"                                px/frame" + ("       m/s" if k_ms else "") +
                  "           px/frame" + ("      m/s" if k_ms else "")]
        for lo in edges[:-1]:
            sel = [i for i, lf_ in zip(goodt, lfs) if lo <= lf_ < lo + step]
            if not sel:
                continue
            v0 = np.array([kept[i][1]["launch_speed"] for i in sel])
            va = np.array([kept[i][1]["speed"] for i in sel])
            se = lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
            lines.append(f"    {lo:5.0f} - {lo + step - 1:<5.0f}   {len(sel):5d}     "
                         f"{v0.mean():6.1f} +- {se(v0):4.1f}" + (f"  {v0.mean() * k_ms:6.0f}" if k_ms else "")
                         + f"      {va.mean():6.1f} +- {se(va):4.1f}" + (f"  {va.mean() * k_ms:6.0f}" if k_ms else ""))
    else:
        step = 10
    size_bins = velocity_size_time_bins(kept, first, step)
    with open(os.path.join(out, "size_velocity_by_time.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["size_phi", "launch_start_frame", "launch_end_frame_exclusive", "n_tracks",
                    "median_launch_speed_px_per_frame", "fastest_launch_speed_px_per_frame",
                    "fastest_launch_speed_se_px_per_frame", "fastest_launch_speed_m_per_s",
                    "fastest_track", "fastest_launch_frame"])
        for row in size_bins:
            w.writerow([f"{row['size_phi']:+.1f}", row["launch_start_frame"], row["launch_end_frame"],
                        row["n"], f"{row['median_px_frame']:.3f}", f"{row['fastest_px_frame']:.3f}",
                        fmt(row["fastest_se_px_frame"]), f"{row['fastest_px_frame'] * k_ms:.2f}"
                        if k_ms else "", row["fastest_track"], f"{row['fastest_launch_frame']:.2f}"])
    lines += ["", "BY PARTICLE SIZE AND LAUNCH TIME (accepted tracks with stable size estimates)",
              "Launch-time intervals are half-open frame ranges; only non-excluded tracks with a stable size",
              "estimate are included. Maximum is the fastest corrected launch speed in that bin.", ""]
    if size_bins:
        lines.append("    Phi     launch frames      n    median launch speed   fastest launch speed   track")
        for row in size_bins:
            median = f"{row['median_px_frame']:.2f} px/frame"
            fastest = f"{row['fastest_px_frame']:.2f} +- {row['fastest_se_px_frame']:.2f} px/frame"
            if k_ms:
                median += f" ({row['median_px_frame'] * k_ms:.1f} m/s)"
                fastest += f" ({row['fastest_px_frame'] * k_ms:.1f} m/s)"
            lines.append(f"    {row['size_phi']:+4.1f}   {row['launch_start_frame']:5d}-"
                         f"{row['launch_end_frame'] - 1:<5d}  {row['n']:4d}  {median:>25s}  "
                         f"{fastest:>37s}  #{row['fastest_track']}")
    else:
        lines.append("    No accepted tracks have both a calibrated and stable Phi size estimate.")
    res["budget_all_launch"], res["budget_all_avg"] = bl, bm_
    lines += ["", "-" * 78, "FOR COMPARISON", "-" * 78]
    for nn in sorted({10, 20} - {a.n_first}):
        lines += stats(good[:nn], f"first {nn} launched", "launch_speed")
    lines += stats(wave, "first wave (automatic: launched before the first clear pause)", "launch_speed")
    n_out = sum(bool(f.get("outlier")) for _, f in kept)
    if n_out:
        lines.append(f"({n_out} track(s) marked 'x' below - speed unlike their neighbours, weak 5-point "
                     f"tracks, tracks random specks could have made (chance > 10^{res['chance_cut']:.1f}, "
                     f"{res['chance_src']}), or launched far from any other particle - are left out of "
                     f"these averages)")
    d = res["drag"]
    if np.isfinite(d["kappa_se"]):
        lines.append(f"drag: measured on {d['n']} long tracks of fast early particles "
                     f"({d['kappa'] / d['kappa_se']:+.1f} sigma"
                     + (f", drag length {1 / d['kappa']:.0f} px" if d["kappa"] > 0 else ", no slowing")
                     + f"); launch speeds corrected by +{100 * d['corr']:.1f}% over the typical "
                     f"{d['path']:.0f} px from the source.")
        lines.append(f"      Its uncertainty (+-{100 * d['corr_se']:.1f}%) is the 'drag correction' line of the "
                     f"error budget.")
    else:
        lines.append("drag: not measurable (too few long tracks), no correction applied")
    lines += ["", "-" * 78, "CHECKS", "-" * 78]
    if bulk:
        lines.append(f"cross-check (cross-correlation of whole frames, no tracking): "
                     f"{bulk['speed']:.1f} px/frame" + (f" = {bulk['speed'] * k_ms:.1f} m/s" if k_ms else "")
                     + f", direction {bulk['angle']:.0f} deg")
    if res["null"] is not None:
        lines.append(f"null test: {res['null']} chance tracks found in the opposite direction, vs "
                     f"{n} accepted -> ~{100 * res['null'] / max(n, 1):.0f}% may be false")
        if res["short_dropped"]:
            lines.append(f"short (3-4 point) tracks were dropped: chance produced {res['null_short']} of them "
                         f"in the opposite direction")
    lines += ["", "-" * 78, "EACH PARTICLE  in launch order: s = small headline, l = large headline, "
              "* = all-size-only first-N comparison, x = left out;",
              "errors: measurement + drag; the scale adds +-" + f"{100 * a.scale_err:g}% to every m/s value)",
              "-" * 78, "",
              " id  mark  launch   ejection (launch) velocity       seen     pts   average velocity"
              + "            size mm / Phi  angle  rms",
              "           frame    px/frame" + ("        m/s" if k_ms else "") + "            frames"
              + "           px/frame" + ("        m/s" if k_ms else "")]
    hset = set(int(i) for i in res["headline"])
    small_set = set(res.get("headline_by_size", {}).get("small", []))
    large_set = set(res.get("headline_by_size", {}).get("large", []))
    for k, (tr, fit) in enumerate(kept):
        if fit.get("outlier") and (k == 0 or not kept[k - 1][1].get("outlier")):
            lines += ["", "LEFT OUT OF THE AVERAGES (reason at the end of the line)"]
        lfr = fit["launch_frame"] + first
        mark = ("  s  " if k in small_set else "  l  " if k in large_set else
                "  *  " if k in hset else ("  x  " if fit.get("outlier") else "     "))
        size_mm = f"{fit['size_mm']:5.2f}" if fit.get("size_mm") is not None else f"{'n/a':>5s}"
        size_phi = f"{fit['size_phi']:+6.1f}" if fit.get("size_phi") is not None else f"{'n/a':>6s}"
        lines.append(f"{k:3d}  {mark} "
                     f"{lfr:6.1f}   {fit['launch_speed']:6.2f} +-{fit['launch_speed_se']:4.2f}"
                     + (f"  {fit['launch_speed'] * k_ms:6.1f} +-{fit['launch_speed_se'] * k_ms:4.1f}" if k_ms else "")
                     + f"   {int(tr[0, 0]) + first:4d}-{int(tr[-1, 0]) + first:<4d} {len(tr):3d}   "
                     f"{fit['speed']:6.2f} +-{fit['speed_se']:4.2f}"
                     + (f"  {fit['speed'] * k_ms:6.1f} +-{fit['speed_se'] * k_ms:4.1f}" if k_ms else "")
                     + f"  {size_mm} / {size_phi}  {fit['angle']:6.1f}  {fit['rms']:.2f}"
                     + (f"   {fit.get('why', '')}" if fit.get("outlier") else ""))
    report = "\n".join(lines)
    with open(os.path.join(out, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    return report


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
RED = "#dc2626"        # small-particle group and launch highlights
BLUE = "#2563eb"       # large-particle headline group
PURPLE = "#7c3aed"     # secondary all-size first-N reference
ORANGE = "#f07c00"     # other counted tracks (the data accent)
GREY = "#9ca3af"       # tracks left out of the averages


def track_color(fit):
    """Color each size-specific headline group and distinguish the secondary overall group."""
    if fit.get("first_small"):
        return RED
    if fit.get("first_large"):
        return BLUE
    if fit.get("first"):
        return PURPLE
    return GREY if fit.get("outlier") else ORANGE


def is_headline_track(fit):
    return bool(fit.get("first_small") or fit.get("first_large") or fit.get("first"))


def _speed_axis(ax, fps, k_ms):
    sec = ax.secondary_yaxis("right", functions=((lambda x: x * k_ms), (lambda x: x / k_ms)) if k_ms
                             else ((lambda x: x * fps / 1e3), (lambda x: x * 1e3 / fps)))
    sec.set_ylabel("speed (m/s)" if k_ms else "speed (kpx/s)")


def save_speed_plot(res, first, fps, k_ms, out):
    """Plot measured speeds over time with the cross-correlation check."""
    from matplotlib.figure import Figure
    bm, kept, wave = res["bm"], res["kept"], res["headline"]
    fig = Figure(figsize=(10, 4.5))
    ax = fig.subplots()
    f = np.arange(len(bm)) + first
    sp = np.hypot(bm[:, 0], bm[:, 1])
    ok = sp > 0
    ax.plot(f[ok], sp[ok], ".", color="0.6", ms=4, label="cross-correlation (whole frame)")
    if kept:
        mids = np.array([tr[:, 0].mean() for tr, _ in kept]) + first
        v = np.array([fit["speed"] for _, fit in kept])
        se = np.nan_to_num(np.array([fit["speed_se"] for _, fit in kept]))
        ax.errorbar(mids, v, yerr=se, fmt="o", ms=3, lw=0.8, color="C0", label="tracked particles")
        if len(wave):
            ax.plot(mids[wave], v[wave], "o", mfc="none", ms=9, color=RED, mew=1.5,
                    label="first particles out of the core")
    ax.set_xlabel("frame (middle of track)")
    ax.set_ylabel("speed (px/frame)")
    _speed_axis(ax, fps, k_ms)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "speed_vs_time.png"), dpi=110)


def save_launch_plot(res, first, fps, k_ms, out):
    """Plot launch speed against launch time, and the launch-time histogram."""
    from matplotlib.figure import Figure
    kept, wave = res["kept"], res["headline"]
    ok = [i for i, (_, f) in enumerate(kept) if np.isfinite(f["launch_frame"])]
    if not ok:
        return
    lf = np.array([kept[i][1]["launch_frame"] for i in ok]) + first
    v0 = np.array([kept[i][1]["launch_speed"] for i in ok])
    se = np.nan_to_num(np.array([kept[i][1]["launch_speed_se"] for i in ok]))
    fig = Figure(figsize=(10, 7))
    ax1, ax2 = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    ax1.errorbar(lf, v0, yerr=se, fmt="none", ecolor="0.65", lw=0.7)
    valid = np.array([not kept[i][1].get("outlier") for i in ok])
    phi = np.array([np.nan if kept[i][1].get("size_phi") is None else kept[i][1]["size_phi"]
                    for i in ok])
    sized = valid & np.isfinite(phi)
    ax1.scatter(lf[~valid], v0[~valid], marker="x", s=18, color="0.65", label="excluded tracks")
    ax1.scatter(lf[valid & ~sized], v0[valid & ~sized], s=18, color="0.45",
                label="accepted, size uncertain")
    if sized.any():
        points = ax1.scatter(lf[sized], v0[sized], c=phi[sized], cmap="viridis", s=24,
                              label="accepted tracks")
        fig.colorbar(points, ax=ax1, pad=0.15, label="particle size (Phi)")
    wv = [ok.index(i) for i in wave if i in ok]
    if wv:
        ax1.plot(lf[wv], v0[wv], "o", mfc="none", ms=10, mew=1.8, color=RED,
                 label=f"first {len(wv)} out: mean {v0[wv].mean():.1f} px/frame"
                 + (f" = {v0[wv].mean() * k_ms:.0f} m/s" if k_ms else ""))
        ax2.axvspan(lf[wv].min(), lf[wv].max(), color=RED, alpha=0.15)
    ax1.set_ylabel("launch speed (px/frame)")
    _speed_axis(ax1, fps, k_ms)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax1.set_title("ejection: launch speed vs. launch time (extrapolated back to the source)")
    ax2.hist(lf, bins=np.arange(np.floor(lf.min()) - 1, np.ceil(lf.max()) + 3, 2), color="C0")
    ax2.set_xlabel("launch frame")
    ax2.set_ylabel("particles")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "launch_history.png"), dpi=110)


def save_plots(raw, first, kept, out, n_overlay, n_gallery, progress=None):
    """Save the track map, overlay frames and the gallery of the first particles out."""
    from matplotlib.figure import Figure

    H, W = raw.shape[1:]
    vmax = float(np.percentile(raw[::max(1, len(raw) // 20)], 99.5))
    figsize = (min(W / 80, 20), min(H / 80, 20) + 0.4)

    def show(ax, f):
        ax.imshow(raw[f], cmap="gray", vmin=0, vmax=vmax)
        ax.set_title(f"frame {f + first}")
        ax.axis("off")

    if not kept:
        return

    # all tracks over the frame where the median track is half-way
    mid = int(np.median([tr[len(tr) // 2, 0] for tr, _ in kept]))
    fig = Figure(figsize=figsize)
    ax = fig.subplots()
    show(ax, mid)
    for k, (tr, fit) in sorted(enumerate(kept), key=lambda e: is_headline_track(e[1][1])):
        c = track_color(fit)
        ax.plot(tr[:, 2], tr[:, 1], "-o", ms=2, lw=1.8 if is_headline_track(fit) else 1, color=c)
        ax.text(tr[0, 2], tr[0, 1] - 4, str(k), color=c, fontsize=7)
    ax.set_title(f"all {len(kept)} accepted tracks, drawn over frame {mid + first} "
                 "(red = <1 mm, blue = >2 mm, purple = all-size-only reference, grey = excluded)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "tracks_map.png"), dpi=100)
    done = 1
    if progress:
        progress(done)

    # overlays on frames spanning the tracked period
    f_lo = int(min(tr[0, 0] for tr, _ in kept))
    f_hi = int(max(tr[-1, 0] for tr, _ in kept))
    for f in np.unique(np.linspace(f_lo, f_hi, n_overlay).astype(int)):
        fig = Figure(figsize=figsize)
        ax = fig.subplots()
        show(ax, f)
        for k, (tr, fit) in sorted(enumerate(kept), key=lambda e: is_headline_track(e[1][1])):
            if tr[0, 0] > f or tr[-1, 0] < f:
                continue
            m = tr[:, 0] <= f
            c, w = track_color(fit), 1.6 if is_headline_track(fit) else 1.0
            ax.plot(tr[:, 2], tr[:, 1], ":", lw=0.8 * w, color=c)
            ax.plot(tr[m, 2], tr[m, 1], "-", lw=1.5 * w, color=c)
            ax.plot(tr[m, 2][-1], tr[m, 1][-1], "o", mfc="none", ms=12, mew=1.5 * w, color=c)
            ax.text(tr[m, 2][-1] + 8, tr[m, 1][-1] - 8, str(k), color=c, fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"overlay_{f + first:04d}.png"), dpi=100)
        done += 1
        if progress:
            progress(done)

    # Show both official size cohorts first, then fill remaining rows in launch order.
    sel = [(k, tr, fit) for k, (tr, fit) in enumerate(kept)
           if fit.get("first_small") or fit.get("first_large")]
    sel += [(k, tr, fit) for k, (tr, fit) in enumerate(kept)
            if not fit.get("outlier") and not (fit.get("first_small") or fit.get("first_large"))][
                :max(0, n_gallery - len(sel))]
    if not sel:
        return
    ncol = min(max(len(tr) for _, tr, _ in sel), 16)
    r = 15
    fig = Figure(figsize=(1.3 * ncol + 1.5, 1.4 * len(sel)))
    axs = fig.subplots(len(sel), ncol, squeeze=False)
    for row, (k, tr, fit) in enumerate(sel):
        for col in range(ncol):
            ax = axs[row, col]
            ax.axis("off")
            if col >= len(tr):
                continue
            f, y, x = int(tr[col, 0]), int(round(tr[col, 1])), int(round(tr[col, 2]))
            pad = np.pad(raw[f].astype(np.float32), r, mode="edge")
            crop = pad[y:y + 2 * r + 1, x:x + 2 * r + 1]
            ax.imshow(crop, cmap="gray", vmin=np.percentile(crop, 1), vmax=np.percentile(crop, 99.5))
            ax.plot([r - 6, r - 3], [r, r], "r-", lw=1)
            ax.plot([r + 3, r + 6], [r, r], "r-", lw=1)
            ax.set_title(f"f{f + first}", fontsize=7)
        axs[row, 0].text(-4, r, f"#{k}  {fit['speed']:.1f} px/fr", ha="right", va="center", fontsize=8,
                         color=track_color(fit) if is_headline_track(fit) else "black",
                         transform=axs[row, 0].transData)
    fig.suptitle("size-specific headline cohorts first; red <1 mm, blue >2 mm "
                 "(the particle should sit between the red ticks in each crop)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / (1.4 * len(sel))))   # room for the title
    fig.savefig(os.path.join(out, "track_gallery.png"), dpi=110)


# --------------------------------------------------------------------------- #
# Viewer and video
# --------------------------------------------------------------------------- #
BG = "#f3f4f6"         # window background
CARD = "#ffffff"
BORDER = "#d9dce1"
FG = "#1f2933"         # main text
MUTED = "#6b7280"
SLATE = "#334155"      # active controls


def track_position(tr, f):
    """(x, y, detected) of a track at frame f; gaps are interpolated."""
    hit = tr[tr[:, 0] == f]
    if len(hit):
        return hit[0, 2], hit[0, 1], True
    return np.interp(f, tr[:, 0], tr[:, 2]), np.interp(f, tr[:, 0], tr[:, 1]), False


def place_label(ax, x, y, off, text, **kw):
    """Label next to a particle, on whichever side keeps it inside the visible image."""
    x0, x1 = sorted(ax.get_xlim())
    y0, y1 = sorted(ax.get_ylim())
    left = x > x1 - 0.25 * (x1 - x0)
    low = y < y0 + 0.12 * (y1 - y0)                  # near the top edge (image y grows downwards)
    return ax.text(x - off if left else x + off, y + off if low else y - off, text,
                   ha="right" if left else "left", va="top" if low else "bottom", clip_on=True, **kw)


def draw_overlay(ax, f, kept, idx, sel=None, labels=False, label_fn=None, source_x=None):
    """Draw the tracks at frame f; the selected one is highlighted with its path back to the source."""
    from matplotlib.collections import LineCollection
    arts, segs, cols, xs, ys, wid = [], [], [], [], [], []
    # first particles out drawn last, on top of the others
    for k in sorted(idx, key=lambda k: is_headline_track(kept[k][1])):
        if k == sel:
            continue
        tr, fit = kept[k]
        x, y, det = track_position(tr, f)
        m = tr[:, 0] <= f
        segs.append(np.column_stack([np.r_[tr[m, 2], x], np.r_[tr[m, 1], y]]))
        cols.append(track_color(fit))
        wid.append(2.0 if is_headline_track(fit) else 1.0)
        xs.append(x)
        ys.append(y)
        if labels and label_fn:
            arts.append(place_label(ax, x, y, 9, label_fn(k, fit), color=cols[-1], fontsize=7, alpha=0.9))
    if segs:
        arts.append(ax.add_collection(LineCollection(segs, colors=cols, linewidths=wid, alpha=0.6)))
        arts.append(ax.scatter(xs, ys, s=110, facecolors="none", edgecolors=cols,
                               linewidths=[1.3 * w for w in wid], alpha=0.9))
    if sel is not None:
        tr, fit = kept[sel]
        c = track_color(fit)
        arts += ax.plot(tr[:, 2], tr[:, 1], ":", color=c, lw=1.0, alpha=0.7)          # whole path
        if source_x is not None and np.isfinite(fit.get("source_y", np.nan)):
            arts += ax.plot([source_x, tr[0, 2]], [fit["source_y"], tr[0, 1]], ":", color=c, lw=1.4)
        if tr[0, 0] <= f <= tr[-1, 0]:
            x, y, det = track_position(tr, f)
            m = tr[:, 0] <= f
            arts += ax.plot(np.r_[tr[m, 2], x], np.r_[tr[m, 1], y], "-", color=c, lw=2.4)
            arts += ax.plot(x, y, "o", mfc="none", mec=c, mew=2.6, ms=24, ls="--" if not det else "")
            if label_fn:
                arts.append(place_label(ax, x, y, 16, label_fn(sel, fit), color=c, fontsize=10,
                                        fontweight="bold"))
    return arts


def show_viewer(raw, first, kept, fps, k_ms, headline=(), source_x=0.0, budget=None, um_per_px=None,
                scale_err=0.0, budget_all=(None, None), extremes=None, title="", budgets_by_size=None,
                n_first=10):
    """Interactive viewer: frame slider, three views, click-to-select and zoom."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, Slider, TextBox

    from matplotlib import font_manager
    plt.rcParams["toolbar"] = "None"
    installed = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in ("Segoe UI", "Helvetica Neue", "Helvetica", "Arial")
                                   if f in installed] or ["DejaVu Sans"]
    for name in ("keymap.back", "keymap.forward", "keymap.pan", "keymap.zoom", "keymap.home",
                 "keymap.save", "keymap.yscale", "keymap.xscale", "keymap.grid", "keymap.grid_minor"):
        if name in plt.rcParams:
            plt.rcParams[name] = []
    n = len(raw)
    H, W = raw.shape[1:]
    hset = [int(i) for i in headline]
    alive_at = [[] for _ in range(n)]
    for k, (tr, _) in enumerate(kept):
        for f in range(int(tr[0, 0]), int(tr[-1, 0]) + 1):
            alive_at[f].append(k)
    vmax = float(np.percentile(raw[::max(1, n // 20)], 99.5))
    speed = (lambda v: f"{v * k_ms:.1f} m/s") if k_ms else (lambda v: f"{v:.2f} px/frame")
    measured_sizes = [fit["size_phi"] for _, fit in kept
                      if not fit.get("outlier") and fit.get("size_phi") is not None]
    average_size = (f"{np.floor(np.mean(measured_sizes) * 2 + 0.5) / 2:.1f} Φ"
                    if measured_sizes else "not calibrated")
    views = ["all", "first", "selected"]
    st = {"f": int(kept[hset[0] if hset else 0][0][0, 0]) if kept else 0,
          "sel": (hset[0] if hset else 0) if kept else None,
          "view": "all", "labels": False, "arts": [], "playing": False, "follow": False}

    # window height fitted to the video's shape, so the image card fills the left column
    figw = 15.5
    x0, cw = 0.012, 0.676
    img_w = (cw - 0.016) * figw                       # inches
    img_h = img_w * H / W
    band_top, band_bot, gap = 0.5, 0.57, 0.25         # inches: status row, slider row, help line
    figh = float(np.clip((img_h + band_top + band_bot + gap) / 0.84, 6.6, 9.5))
    img_h = min(img_h, 0.84 * figh - band_top - band_bot - gap)
    fig = plt.figure(figsize=(figw, figh), facecolor=BG)
    keep = []      # widgets stop working once nothing references them
    try:
        fig.canvas.manager.set_window_title("Ejection velocity - tracking viewer")
    except Exception:
        pass

    def card(rect, heading=None):
        c = fig.add_axes(rect, facecolor=CARD)
        c.set_xticks([]); c.set_yticks([])
        for sp in c.spines.values():
            sp.set_color(BORDER)
        if heading:
            c.text(0.04, 0.955, heading, transform=c.transAxes, va="top", fontsize=9.5,
                   fontweight="bold", color=MUTED)
        return c

    def button(rect, text, cb):
        b = Button(fig.add_axes(rect), text, color=CARD, hovercolor="#eef0f3")
        b.label.set_fontsize(9)
        b.label.set_color(FG)
        for sp in b.ax.spines.values():
            sp.set_color(BORDER)
        b.on_clicked(cb)
        return b

    # header
    hdr = fig.add_axes([0, 0.935, 1, 0.065], facecolor=CARD)
    hdr.set_xticks([]); hdr.set_yticks([])
    for side, sp in hdr.spines.items():
        sp.set_visible(side == "bottom")
        sp.set_color(BORDER)
    hdr.text(0.012, 0.5, "Ejection velocity analysis", va="center", fontsize=15, fontweight="bold", color=FG)
    hdr.text(0.988, 0.5, title, va="center", ha="right", fontsize=10, color=MUTED)

    # image card: status line, view buttons, image, frame slider
    u = 1.0 / figh                                    # one inch, as a fraction of the height
    ih = img_h * u
    ch = ih + (band_top + band_bot) * u
    cy = 0.915 - ch
    card([x0, cy, cw, ch])
    status = fig.text(x0 + 0.01, cy + ch - 0.24 * u, "", va="center", fontsize=10.5, color=FG)
    buttons = []
    for i, (v, t) in enumerate(zip(views, ["All tracks", "Size groups", "Selected only"])):
        buttons.append(button([x0 + cw - 0.008 - 0.084 * (3 - i), cy + ch - 0.38 * u, 0.08, 0.27 * u], t,
                              lambda _e, v=v: set_view(v)))
    aw = img_h * W / H / figw
    ax = fig.add_axes([x0 + 0.008 + (cw - 0.016 - aw) / 2, cy + band_bot * u, aw, ih], facecolor="black")
    im = ax.imshow(raw[st["f"]], cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(BORDER)
    axs = fig.add_axes([x0 + 0.06, cy + 0.2 * u, cw - 0.12, 0.17 * u], facecolor="#e5e7eb")
    slider = Slider(axs, "Frame", first, first + n - 1, valinit=st["f"] + first, valstep=1,
                    color=SLATE, initcolor="none",
                    handle_style=dict(facecolor=CARD, edgecolor=SLATE, size=12))
    slider.label.set_color(FG)
    slider.valtext.set_color(FG)
    fig.text(x0 + 0.004, cy - 0.2 * u, "Click a particle to select it   n / p  next / previous   left / right  frame   "
             "up / down  10 frames   space  play   v  view   mouse wheel  zoom   z  zoom on particle   "
             "r  reset   l  labels   + / -  brightness   q  quit", fontsize=8.5, color=MUTED)

    # results card
    rx, rw = 0.700, 0.288
    rc = card([rx, 0.50, rw, 0.415], "RESULTS")
    rt = lambda x, y, txt, **kw: rc.text(x, y, txt, transform=rc.transAxes, **kw)
    budgets_by_size = budgets_by_size or {}
    rt(0.04, 0.84, f"Initial ejection velocity (first up to {n_first} per size class)",
       fontsize=10, color=FG)
    def class_value(b):
        if k_ms:
            error = f"{b['total_ms']:.1f}" if np.isfinite(b["total_ms"]) else "not measured"
            return f"{b['mean_ms']:.1f} ± {error} m/s"
        error = f"{b['rel']:.2f}" if np.isfinite(b["rel"]) else "not measured"
        return f"{b['mean']:.2f} ± {error} px/frame"
    for band, label, y in (("small", "Small (<1 mm)", 0.73), ("large", "Large (>2 mm)", 0.64)):
        class_budget = budgets_by_size.get(band)
        rt(0.04, y, f"{label} (n={class_budget['n']})" if class_budget else f"{label} (no eligible tracks)",
           fontsize=9, color=FG)
        rt(0.48, y, class_value(class_budget) if class_budget else "not measured",
           fontsize=9.2, color=FG, fontweight="bold")
    if budget:
        ref_value = class_value(budget)
        rt(0.04, 0.56, f"All-size first {budget['n']} (secondary): {ref_value}", fontsize=8.2, color=MUTED)
    rt(0.04, 0.51, f"Mean size (confident tracks, n={len(measured_sizes)}): {average_size}",
       fontsize=9, color=FG)
    rc.axhline(0.48, 0.04, 0.96, color=BORDER, lw=0.8)
    bl, ba = budget_all
    if bl and ba:
        rt(0.04, 0.445, f"All particles  (n = {ba['n']})", fontsize=10, color=FG)
        val = (lambda b: f"{b['mean_ms']:.1f} ± {b['total_ms']:.1f} m/s") if k_ms else \
            (lambda b: f"{b['mean']:.2f} ± {b['rel']:.2f} px/frame")
        rt(0.07, 0.39, "Ejection", fontsize=9.5, color=MUTED)
        rt(0.40, 0.39, val(bl), fontsize=10.5, color=FG, fontweight="bold")
        rt(0.07, 0.33, "Average", fontsize=9.5, color=MUTED)
        rt(0.40, 0.33, val(ba), fontsize=10.5, color=FG, fontweight="bold")
    rc.axhline(0.285, 0.04, 0.96, color=BORDER, lw=0.8)
    if extremes:
        for row, (name, key) in enumerate((("Fastest particle", "fastest"), ("Slowest particle", "slowest"))):
            k = extremes[key]
            fit = kept[k][1]
            yy = 0.215 - row * 0.12
            rt(0.04, yy, name, fontsize=9.5, color=MUTED)
            rt(0.40, yy, f"#{k}   {speed(fit['launch_speed'])}", fontsize=10.5, color=FG, fontweight="bold")
            rt(0.40, yy - 0.055, f"launched frame {fit['launch_frame'] + first:.1f}", fontsize=8, color=MUTED)
            keep.append(button([rx + rw * 0.80, 0.50 + 0.415 * (yy - 0.035), rw * 0.16, 0.03], "Show",
                               lambda _e, k=k: select(k)))

    # selected particle card: zoom on the left, numbers on the right
    sc = card([rx, 0.075, rw, 0.41], None)
    # jump straight to a particle by its number
    goto = TextBox(fig.add_axes([rx + rw * 0.72, 0.075 + 0.41 * 0.89, rw * 0.13, 0.41 * 0.085]), "Go to #  ",
                   color=CARD, hovercolor="#eef0f3", textalignment="center")
    goto.label.set_fontsize(9)
    goto.label.set_color(MUTED)
    for sp in goto.ax.spines.values():
        sp.set_color(BORDER)
    go_msg = sc.text(0.96, 0.85, "", transform=sc.transAxes, ha="right", va="bottom", fontsize=8,
                     color="#b91c1c")

    def on_goto(text):
        text = text.strip().lstrip("#")
        if not text:
            return
        if text.isdigit() and int(text) < len(kept):
            go_msg.set_text("")
            select(int(text))
        else:
            go_msg.set_text(f"no particle #{text} (0-{len(kept) - 1})")
            fig.canvas.draw_idle()
        goto.set_val("")                   # fires on_goto("") again, which returns at once

    goto.on_submit(on_goto)
    keep.append(goto)
    sel_head = sc.text(0.04, 0.955, "", transform=sc.transAxes, va="top", fontsize=9.5, fontweight="bold",
                       color=MUTED)
    zs = 0.41 * figh * 0.5 / (rw * figw)
    axz = fig.add_axes([rx + 0.012, 0.075 + 0.41 * 0.2, rw * zs, 0.41 * 0.5], facecolor="black")
    imz = axz.imshow(np.zeros((61, 61)), cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
    axz.set_xticks([]); axz.set_yticks([])
    for sp in axz.spines.values():
        sp.set_color(BORDER)
    zc = axz.plot(30, 30, "o", mfc="none", mec=ORANGE, mew=2, ms=26)[0]
    zcap = sc.text(0.04, 0.06, "", transform=sc.transAxes, fontsize=8, color=MUTED)
    labels_ = ["Status", "Launched", "Ejection", "Average", "Size", "Track time", "Frames", "Direction",
               "Scatter"]
    vx = 0.04 + zs + 0.04
    for r, lab in enumerate(labels_):
        sc.text(vx, 0.80 - r * 0.075, lab, transform=sc.transAxes, fontsize=9, color=MUTED)
    vals = [sc.text(vx + 0.17, 0.80 - r * 0.075, "", transform=sc.transAxes, fontsize=9.5, color=FG)
            for r in range(len(labels_))]
    note = sc.text(vx, 0.80 - len(labels_) * 0.075, "Times are seconds since video frame 0.",
                   transform=sc.transAxes, fontsize=7.5, color=MUTED)

    def label(k, fit):
        tr = kept[k][0]
        start = (tr[0, 0] + first) / fps
        end = (tr[-1, 0] + first) / fps
        return f"#{k}  {speed(fit['launch_speed'])}  {start:.3f}-{end:.3f} s"

    def visible(f):
        if st["view"] == "all":
            return alive_at[f]
        if st["view"] == "first":
            return [k for k in alive_at[f] if k in hset]
        return []

    def zoom_to_selected():
        tr = kept[st["sel"]][0]
        xa, xb = tr[:, 2].min(), tr[:, 2].max()
        ya, yb = tr[:, 1].min(), tr[:, 1].max()
        cx, cyy = (xa + xb) / 2, (ya + yb) / 2
        half = max(xb - xa, (yb - ya) * W / H, 160) / 2 + 60
        ax.set_xlim(max(cx - half, -0.5), min(cx + half, W - 0.5))
        hy = half * H / W
        ax.set_ylim(min(cyy + hy, H - 0.5), max(cyy - hy, -0.5))

    def redraw(_=None):
        f = int(slider.val) - first
        st["f"] = f
        im.set_data(raw[f])
        for a_ in st["arts"]:
            a_.remove()
        s_ = st["sel"]
        st["arts"] = draw_overlay(ax, f, kept, visible(f), s_, st["labels"], label, source_x)
        status.set_text(f"Frame {f + first}     t = {(f + first) / fps * 1e6:.0f} µs     "
                        f"{len(alive_at[f])} particles in view")
        for b, v in zip(buttons, views):
            on = st["view"] == v
            b.color = SLATE if on else CARD
            b.ax.set_facecolor(b.color)
            b.label.set_color("white" if on else FG)
        if s_ is not None:
            tr, fit = kept[s_]
            fz = int(np.clip(f, tr[0, 0], tr[-1, 0]))
            x, y, det = track_position(tr, fz)
            pad = np.pad(raw[fz], 30, mode="edge")
            crop = pad[int(round(y)):int(round(y)) + 61, int(round(x)):int(round(x)) + 61]
            imz.set_data(crop)
            lo = np.percentile(crop, 1)
            imz.set_clim(lo, max(np.percentile(crop, 99.5), lo + 1))
            inside = tr[0, 0] <= f <= tr[-1, 0]
            zc.set_visible(inside)
            zc.set_markeredgecolor(track_color(fit))
            zcap.set_text(("detected in this frame" if det else "missed here, position interpolated")
                          if inside else "not in this frame - press a")
            why = {"speed unlike neighbours": "odd speed", "weak track": "weak track",
                   "isolated launch": "lone launch", "could be chance": "could be chance",
                   "not from the core": "not from core"}.get(fit.get("why", ""), "")
            group = ("small headline (<1 mm)" if fit.get("first_small") else
                     "large headline (>2 mm)" if fit.get("first_large") else
                     "all-size comparison" if fit.get("first") else "")
            status_txt = group or (f"excluded ({why})" if fit.get("outlier") else "counted")
            sel_head.set_text(f"SELECTED PARTICLE  #{s_}")
            ls, lse = fit["launch_speed"], fit["launch_speed_se"]
            if k_ms:
                ej = f"{ls * k_ms:.1f} ± {lse * k_ms:.1f} m/s"
                av = f"{fit['speed'] * k_ms:.1f} ± {fit['speed_se'] * k_ms:.1f} m/s"
            else:
                ej = f"{ls:.2f} ± {lse:.2f} px/frame"
                av = f"{fit['speed']:.2f} ± {fit['speed_se']:.2f} px/frame"
            note.set_text("Times are seconds since video frame 0."
                          + (f"\nThe scale adds ± {100 * scale_err:g}% to both speeds." if k_ms else ""))
            size = (f"{fit['size_phi']:+.1f} Φ" if fit["size_phi"] is not None else
                    "not calibrated" if um_per_px is None else "uncertain")
            track_start = (tr[0, 0] + first) / fps
            track_end = (tr[-1, 0] + first) / fps
            for t, v in zip(vals, [status_txt, f"frame {fit['launch_frame'] + first:.1f}", ej, av,
                                   size, f"{track_start:.3f}-{track_end:.3f} s",
                                   f"{int(tr[0, 0]) + first}-{int(tr[-1, 0]) + first} ({len(tr)} pts)",
                                   f"{fit['angle']:+.1f}°", f"{fit['rms']:.2f} px"]):
                t.set_text(v)
            vals[0].set_color(RED if fit.get("first") else GREY if fit.get("outlier") else FG)
        if st["follow"] and s_ is not None:
            zoom_to_selected()
        fig.canvas.draw_idle()

    slider.on_changed(redraw)

    def go(f):
        slider.set_val(int(np.clip(f, 0, n - 1)) + first)

    def select(k, jump=True):
        st["sel"] = k
        if jump and not (kept[k][0][0, 0] <= st["f"] <= kept[k][0][-1, 0]):
            go(int(kept[k][0][0, 0]))
        redraw()

    def set_view(v):
        st["view"] = v
        redraw()

    timer = fig.canvas.new_timer(interval=120)
    timer.add_callback(lambda: go(st["f"] + 1 if st["f"] < n - 1 else 0))

    def on_key(e):
        if goto.capturekeystrokes:          # typing in the "Go to" box
            return
        k = e.key
        if k == "right":
            go(st["f"] + 1)
        elif k == "left":
            go(st["f"] - 1)
        elif k == "up":
            go(st["f"] + 10)
        elif k == "down":
            go(st["f"] - 10)
        elif k == " ":
            st["playing"] = not st["playing"]
            timer.start() if st["playing"] else timer.stop()
        elif k in ("+", "=", "-"):
            im.set_clim(0, im.get_clim()[1] * (0.75 if k != "-" else 1.33))
            fig.canvas.draw_idle()
        elif k == "v":
            set_view(views[(views.index(st["view"]) + 1) % 3])
        elif k == "l":
            st["labels"] = not st["labels"]
            redraw()
        elif k == "z" and st["sel"] is not None:
            st["follow"] = not st["follow"]
            if not st["follow"]:
                ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5)
            redraw()
        elif k == "r":
            st["follow"] = False
            ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5)
            fig.canvas.draw_idle()
        elif k in ("n", "p") and kept:
            order = hset + [i for i in range(len(kept)) if i not in hset] if st["view"] == "first" \
                else list(range(len(kept)))
            i = order.index(st["sel"]) if st["sel"] in order else -1
            select(order[(i + (1 if k == "n" else -1)) % len(order)])
        elif k == "a" and st["sel"] is not None:
            go(int(kept[st["sel"]][0][0, 0]))

    def on_click(e):
        if e.inaxes is not ax or e.button != 1 or e.xdata is None:
            return
        cand = alive_at[st["f"]]
        if not cand:
            return
        pos = np.array([track_position(kept[k][0], st["f"])[:2] for k in cand])
        d = np.hypot(pos[:, 0] - e.xdata, pos[:, 1] - e.ydata)
        j = int(np.argmin(d))
        xa, xb = ax.get_xlim()
        if d[j] <= max(15.0, 0.03 * abs(xb - xa)):
            select(cand[j], jump=False)

    def on_scroll(e):
        if e.inaxes is not ax or e.xdata is None:
            return
        st["follow"] = False
        sc_ = 1 / 1.3 if e.button == "up" else 1.3
        xa, xb = ax.get_xlim(); ya, yb = ax.get_ylim()
        nw = min((xb - xa) * sc_, W)
        nh = min((ya - yb) * sc_, H)
        cx = float(np.clip(e.xdata - (e.xdata - xa) * sc_, -0.5, W - 0.5 - nw))
        cyy = float(np.clip(e.ydata - (e.ydata - yb) * sc_, -0.5, H - 0.5 - nh))
        ax.set_xlim(cx, cx + nw)
        ax.set_ylim(cyy + nh, cyy)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    redraw()
    try:  # bring window to front, near the top of the screen
        win = fig.canvas.manager.window
        win.geometry("+30+10")
        win.attributes("-topmost", 1)
        win.after(800, lambda: win.attributes("-topmost", 0))
        win.focus_force()
    except Exception:
        pass
    plt.show()


def save_video(raw, first, kept, fps, k_ms, path, frame_ms=120, progress=None):
    """Write the tracking overlay as MP4 (needs ffmpeg) or GIF."""
    import shutil
    import subprocess
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    if not kept:
        print("video  : no tracks, nothing to save")
        return
    f0 = max(0, int(min(tr[0, 0] for tr, _ in kept)) - 3)
    f1 = min(len(raw) - 1, int(max(tr[-1, 0] for tr, _ in kept)) + 3)
    H, W = raw.shape[1:]
    alive_at = [[] for _ in range(len(raw))]
    for k, (tr, _) in enumerate(kept):
        for f in range(int(tr[0, 0]), int(tr[-1, 0]) + 1):
            alive_at[f].append(k)
    vmax = float(np.percentile(raw[::max(1, len(raw) // 20)], 99.5))
    fig = Figure(figsize=(W / 100, H / 100 + 0.35), dpi=100, facecolor=BG)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, H / (H + 35)])
    ax.axis("off")
    im = ax.imshow(raw[f0], cmap="gray", vmin=0, vmax=vmax)
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5)
    title = fig.text(0.01, 1 - 0.5 * 35 / (H + 35), "", va="center", fontsize=10, color=FG)
    use_mp4 = path.lower().endswith(".mp4") and shutil.which("ffmpeg")
    if path.lower().endswith(".mp4") and not use_mp4:
        path = os.path.splitext(path)[0] + ".gif"
        print("video  : ffmpeg not found -> writing GIF instead")
    frames, proc, arts = [], None, []
    for f in range(f0, f1 + 1):
        if progress:
            progress(f - f0 + 1, f1 - f0 + 1)
        im.set_data(raw[f])
        for a_ in arts:
            a_.remove()
        arts = draw_overlay(ax, f, kept, alive_at[f])
        title.set_text(f"frame {f + first}   t = {(f + first) / fps * 1e6:.0f} us   "
                       f"{len(alive_at[f])} tracked particles")
        canvas.draw()
        rgb = np.asarray(canvas.buffer_rgba())[..., :3]
        if use_mp4:
            if proc is None:
                h, w = rgb.shape[:2]
                proc = subprocess.Popen(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                     "-s", f"{w}x{h}", "-r", str(1000 / frame_ms), "-i", "-",
                     "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", path],
                    stdin=subprocess.PIPE)
            proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        else:
            from PIL import Image
            frames.append(Image.fromarray(rgb.copy()))
    if proc:
        proc.stdin.close()
        proc.wait()
    else:
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=frame_ms, loop=0)
    print(f"video  : {path}  (frames {f0 + first}-{f1 + first})")


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def can_open_window():
    import matplotlib
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    # non-interactive backends can only write files (note: "TkAgg" IS interactive)
    b = matplotlib.get_backend().lower()
    return b not in ("agg", "pdf", "ps", "svg", "pgf", "cairo", "template") and "inline" not in b


def is_supported_video(path):
    with open(path, "rb") as f:
        header = f.read(12)
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        return header[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
    return ext == ".avi" and header[:4] == b"RIFF" and header[8:12] == b"AVI "


def resolve_video(path):
    """Return a supported video (also when given its .chd), or None with a message."""
    if not os.path.isfile(path):
        print(f"  not found: {path}")
        return None
    if path.lower().endswith(".chd"):
        base = path[:-4]
        cands = [base]
        for ext in ("tif", "tiff", "avi"):
            if base.lower().endswith(ext):
                cands.append(base[:-len(ext)] + "." + ext)
        cands.extend(base + ext for ext in (".tif", ".tiff", ".avi"))
        for cand in cands:
            if os.path.isfile(cand) and is_supported_video(cand):
                print(f"  that is the header (.chd) - using the video next to it: {cand}")
                return cand
        print("  that is the Phantom header (.chd), not the video - please give the .tif or .avi file")
        return None
    if not is_supported_video(path):
        print(f"  not a supported TIFF or AVI video: {path}")
        return None
    return path


def ask_inputs(a):
    """Ask for the video and frames when no path is given; source and scale are automatic."""
    print("eject_velocity - particle tracking\n")
    while True:
        path = input("Path to the .tif or .avi video (you can drag the file into this window): ").strip()
        path = path.strip('"').strip("'").replace("\\ ", " ")
        if path.startswith("& "):  # PowerShell drag-and-drop adds "& '...'"
            path = path[2:].strip().strip("'").strip('"')
        path = resolve_video(os.path.expanduser(path))
        if path:
            break
        print()
    a.video = path
    if a.start == 0:
        default_range = "whole video" if a.end is None else f"frames 0-{a.end - 1}"
        r = input(f"Frames to analyse, e.g. 40-160 (Enter = {default_range}): ").strip()
        if "-" in r:
            lo, hi = r.split("-", 1)
            a.start, a.end = int(lo), int(hi) + 1
    print("Source position and scale will be detected from the 27.7 mm hole "
          "(use --source-x or --um-per-px to override).\n")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", nargs="?", help="multi-page TIFF or AVI video (asked for if omitted)")
    p.add_argument("--chd", help="Phantom header (auto-detected next to the video)")
    p.add_argument("--fps", type=float, help="frame rate; overrides the .chd value")
    p.add_argument("--um-per-px", type=float,
                   help="manual spatial calibration in micrometres per pixel (default: measure the 27.7 mm source hole)")
    p.add_argument("--start", type=int, default=0, help="first frame (0-based) [0]")
    frame_group = p.add_mutually_exclusive_group()
    frame_group.add_argument("--end", type=int, default=argparse.SUPPRESS,
                             help=f"stop before this frame [default: {DEFAULT_END_FRAME}]")
    frame_group.add_argument("--full-video", dest="end", action="store_const", const=None,
                             help="process to the end of the video instead of the default frame limit")
    p.set_defaults(end=DEFAULT_END_FRAME)
    p.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="only detect particles inside this rectangle (pixels)")
    p.add_argument("--source-x", type=float, default=None,
                   help="manual x position of the ejection source, px (default: detect the source-hole center)")
    p.add_argument("--scale-err", type=float, default=None,
                   help="relative scale uncertainty (default: estimated from the automatic hole fit, at least 5%%)")
    g = p.add_argument_group("ejection velocity")
    g.add_argument("--n-first", type=int, default=10,
                   help="number averaged independently in each size-specific headline group [10]")
    g.add_argument("--chance-cut", type=float, default=None,
                   help="leave out tracks that random specks could have made with probability above "
                   "10^this (log10) [set from the null test: beat ~95%% of its chance tracks; -2.5 without it]")
    g.add_argument("--core-margin", type=float, default=0.5,
                   help="leave out tracks whose path back to the source misses the core: the height "
                   "range long tracks come from, widened by this fraction of its size; -1 = off [0.5]")
    g.add_argument("--iso-gap", type=float, default=10.0,
                   help="leave out of the averages a particle with fewer than 2 others launched within this "
                   "many frames (a lone track far before the ejection is almost always noise); 0 = off [10]")
    g.add_argument("--wave-gap", type=float, default=8.0,
                   help="the first wave ends at the largest pause between launches, if it is longer than "
                   "this many frames (and 4x the typical spacing) [8]")
    g.add_argument("--avg-until", type=float, default=None, metavar="FRAME",
                   help="'all particles combined' averages: only particles launched up to this frame "
                   "(e.g. to leave out the slow cloud that follows the ejection) [all]")
    g.add_argument("--wave-end", type=float, default=None,
                   help="set the end of the first wave by hand: particles launched up to this frame")
    g.add_argument("--colleague-windows", default=None, metavar="CSV",
                   help="per-experiment observed-time ranges CSV (experiment_id,start_seconds,end_seconds); "
                   "the comparison window is widened to 1.5x")
    g = p.add_argument_group("detection")
    g.add_argument("--sigma", type=float, default=1.5, help="particle size scale in px (LoG sigma) [1.5]")
    g.add_argument("--thresh", type=float, default=5.0,
                   help="detection threshold for starting a track, noise units [5]")
    g.add_argument("--thresh-weak", type=float, default=3.5,
                   help="lower threshold for points that continue an existing track [3.5]")
    g.add_argument("--min-bg", type=float, default=0.04,
                   help="only detect where the local backlight is above this fraction of the "
                   "video's bright level, counted from the black level - particles are invisible in "
                   "unlit areas [0.04]")
    g.add_argument("--black", type=float, default=None,
                   help="camera black level in grey levels [measured from the video]")
    g.add_argument("--scales", type=float, nargs="+", default=[1.0, 2.0],
                   help="speck sizes searched, in units of --sigma; larger ones catch big or "
                   "motion-blurred particles [1 2]")
    g.add_argument("--blob-ratio", type=float, default=0.3,
                   help="roundness test 0..1: rejects edges/streaks, keeps round specks [0.3]")
    g.add_argument("--blob-ratio-big", type=float, default=0.15,
                   help="roundness test for the larger sizes (blurred specks are elongated) [0.15]")
    g.add_argument("--bg-frames", type=int, default=7,
                   help="frames in the running median that makes the background (removes LEDs, dirt and "
                   "anything static; particles must move more than their size per frame). "
                   "0 = blur each frame instead [7]")
    g.add_argument("--noise", choices=("level", "global", "local"), default="level",
                   help="noise level for the threshold: per background brightness (dim and bright "
                   "areas each get their own), one per frame, or per 32x32 block [level]")
    g.add_argument("--bg-sigma", type=float, default=8.0,
                   help="smoothing of the background when deciding where the light is, px [8]")
    g = p.add_argument_group("tracking")
    g.add_argument("--min-speed", type=float, default=None,
                   help="min speed, px/frame, for building and for keeping tracks "
                   "[build from 3; keep from 0.5 x 10th percentile of the cross-correlation shifts]")
    g.add_argument("--max-speed", type=float, default=None,
                   help="max speed, px/frame [1.4 x 90th percentile of cross-correlation shifts]")
    g.add_argument("--direction", type=float, default=None,
                   help="direction of travel, deg: 0=right 90=up 180=left 270=down "
                   "[from cross-correlation estimate]")
    g.add_argument("--dir-tol", type=float, default=30.0, help="allowed deviation from --direction, deg [30]")
    g.add_argument("--no-prior", action="store_true",
                   help="ignore the cross-correlation estimate: any direction, "
                   "--min-speed..--max-speed (defaults 3..80)")
    g.add_argument("--fast-min", type=float, default=55.0,
                   help="fast-particle line search: from this speed, px/frame (slower particles stay long "
                   "enough on each LED panel for the normal tracker) [55]")
    g.add_argument("--fast-max", type=float, default=160.0,
                   help="fast-particle line search: up to this speed, px/frame (0 = off) [160]")
    g.add_argument("--fast-p", type=float, default=1e-5,
                   help="fast-particle line search: keep a line only if chance would give its hits with "
                   "probability below this [1e-5]")
    g.add_argument("--max-pred-err", type=float, default=3.0,
                   help="max distance from the predicted position, px [3]")
    g.add_argument("--max-gap", type=int, default=1,
                   help="frames a particle may be missed while building tracklets [1]")
    g.add_argument("--max-gap-close", type=int, default=10,
                   help="max frames between two pieces of the same particle to join them (0 = off) [10]")
    g.add_argument("--max-lit-miss", type=int, default=2,
                   help="when joining, max missed frames where the particle should have been visible [2]")
    g.add_argument("--min-len", type=int, default=5, help="min points per particle track [5]")
    g.add_argument("--max-rms", type=float, default=0.6,
                   help="max RMS scatter about the motion model, px - real particles are very straight [0.6]")
    g.add_argument("--short-score", type=float, default=8.0,
                   help="accept 3-4 point tracks only if every point is at least this strong "
                   "(0 = never accept short tracks) [8]")
    g.add_argument("--short-null-frac", type=float, default=0.15,
                   help="drop all short tracks if the null test finds more than this fraction of them "
                   "going the opposite way [0.15]")
    g.add_argument("--short-rms", type=float, default=0.35,
                   help="max RMS scatter for short (3-4 point) tracks, px [0.35]")
    g.add_argument("--max-accel", type=float, default=1.5,
                   help="max deceleration (px/frame^2) accepted for long tracks of particles slowed by "
                   "drag [1.5]")
    g.add_argument("--cont-frac", type=float, default=0.8,
                   help="continuation test: reject a track if, beyond its ends, it is missed in at least this "
                   "fraction of the frames where it should have been visible (0 = off) [0.8]")
    g.add_argument("--cont-min-lit", type=int, default=4,
                   help="continuation test: ...and there are at least this many such frames [4]")
    g.add_argument("--no-null", action="store_true", help="skip the null test (faster)")
    g = p.add_argument_group("performance")
    g.add_argument("--parallel", action="store_true",
                   help=f"use {PARALLEL_WORKERS} threads for independent per-frame detection (default: sequential)")
    g = p.add_argument_group("output")
    g.add_argument("--out", default=None, help="output directory [<video name>_velocity]")
    g.add_argument("--append-to", default=None, metavar="CSV",
                   help="also add this video's ejection velocity as a row to this CSV table "
                   "(collects all experiments in one file)")
    g.add_argument("--n-overlay", type=int, default=8, help="number of overlay PNGs [8]")
    g.add_argument("--no-plots", action="store_true")
    g.add_argument("--no-viewer", action="store_true", help="don't open the interactive tracking viewer")
    g.add_argument("--save-video", nargs="?", const="tracking.mp4", default=None, metavar="NAME",
                   help="also save the orange tracking overlay as a video in the output folder "
                   "(MP4 needs ffmpeg, otherwise GIF) [tracking.mp4]")
    return p


def main():
    a = build_parser().parse_args()
    if not a.video:
        ask_inputs(a)
    else:
        a.video = resolve_video(a.video) or sys.exit(1)

    out = a.out or os.path.splitext(a.video)[0] + "_velocity"
    os.makedirs(out, exist_ok=True)

    chd = a.chd or find_chd(a.video)
    info = read_chd(chd) if chd else {}
    fps = a.fps or info.get("fps")
    if not fps and sys.stdin.isatty():
        r = input(f"No Phantom .chd header next to the video - frame rate in frames per second "
                  f"(Enter = {DEFAULT_FPS:g}): ").strip()
        fps = float(r) if r else DEFAULT_FPS
    if not fps:
        sys.exit("Frame rate unknown: pass --fps (no Phantom .chd header found).")
    print(f"header : {chd or '-'}  {info.get('camera', '')}")
    print(f"fps    : {fps:g}  (one frame = {1e6 / fps:g} us)")

    a.colleague_window_info = None
    a.colleague_window_frames = None
    if a.colleague_windows:
        try:
            windows = load_colleague_windows(a.colleague_windows)
        except (OSError, ValueError) as exc:
            sys.exit(f"Could not load colleague observation windows: {exc}")
        exp_id = experiment_id_from_path(a.video)
        source_window = windows.get(exp_id) if exp_id is not None else None
        if source_window is None:
            print(f"colleague window: no source interval for experiment {exp_id or '(unknown)'}")
        else:
            expanded = expand_time_window(*source_window)
            a.colleague_window_frames = (expanded[0] * fps, expanded[1] * fps)
            a.colleague_window_info = {
                "experiment_id": exp_id,
                "start_s": source_window[0],
                "end_s": source_window[1],
                "expanded_start_s": expanded[0],
                "expanded_end_s": expanded[1],
            }
            print(f"colleague window: {source_window[0]:.6f}-{source_window[1]:.6f} s "
                  f"-> {expanded[0]:.6f}-{expanded[1]:.6f} s (1.5x)")

    steps = Steps(step_names(a))
    raw, end = load_video(a.video, a.start, a.end, steps.bar("loading video"))
    first = a.start
    print(f"frames : {first}..{end - 1}  ({len(raw)} frames, {raw.shape[2]}x{raw.shape[1]} px, {raw.dtype})")
    a.source_auto = a.source_x is None
    a.scale_auto = a.um_per_px is None
    a.auto_calibration = None
    if a.source_auto or a.scale_auto:
        try:
            a.auto_calibration = detect_source_and_scale(raw)
        except ValueError as exc:
            sys.exit(f"Automatic source/scale detection failed: {exc}. "
                     "Use --source-x and/or --um-per-px to specify values manually.")
        if a.source_auto:
            a.source_x = a.auto_calibration["source_x"]
        if a.scale_auto:
            a.um_per_px = a.auto_calibration["um_per_px"]
    if a.scale_err is None:
        a.scale_err = (a.auto_calibration["relative_error"]
                       if a.scale_auto and a.auto_calibration else 0.05)
    if a.um_per_px:
        scale_status = f"{a.um_per_px:.1f} um/px" if a.scale_auto else f"{a.um_per_px:g} um/px"
        if a.scale_auto:
            scale_status += f" (auto; hole diameter {a.auto_calibration['major_diameter_px']:.1f} px)"
        else:
            scale_status += " (manual)"
        print(f"scale  : {scale_status}")
    else:
        print("scale  : not given -> px only (use --um-per-px for m/s)")
    source_value = f"{a.source_x:.1f}" if a.source_auto else f"{a.source_x:g}"
    source_status = f"x = {source_value} px"
    if a.source_auto:
        source_status += " (auto-detected hole center)"
    print(f"source : {source_status}")
    print(f"parallel: {'on' if a.parallel else 'off'}"
          + (f" ({PARALLEL_WORKERS} frame-detection threads)" if a.parallel else ""))
    k_ms = fps * a.um_per_px * 1e-6 if a.um_per_px else None   # px/frame -> m/s
    res = analyze(raw, a, steps=steps)

    prog = steps.bar("writing report", "files")
    prog(0, 2)
    res["budget"] = error_budget(res, a, k_ms)
    res["budget_by_size"] = {
        band: error_budget(res, a, k_ms, indices)
        for band, indices in res["headline_by_size"].items()
    }
    res["budget_first_wave_by_size"] = {
        band: error_budget(res, a, k_ms, indices)
        for band, indices in res["first_wave_by_size"].items()
    }
    res["budget_colleague_window_by_size"] = {
        band: error_budget(res, a, k_ms, indices)
        for band, indices in res["colleague_window_by_size"].items()
    }
    report = write_outputs(res, a, out, first, fps, k_ms, end)
    prog(1, 2)
    write_budget_csv(res["budget"], res, a, out, fps, k_ms, end)
    prog(2, 2)

    if not a.no_plots:
        n_plots = 4 + len(np.unique(np.linspace(0, 1, a.n_overlay)))
        prog = steps.bar("plots", "images")
        prog(0, n_plots)
        save_speed_plot(res, first, fps, k_ms, out)
        prog(1, n_plots)
        save_launch_plot(res, first, fps, k_ms, out)
        prog(2, n_plots)
        save_plots(raw, first, res["kept"], out, a.n_overlay, max(2 * a.n_first, 20),
                   progress=lambda i: prog(min(2 + i, n_plots), n_plots))
        prog(n_plots, n_plots)
    if a.save_video:
        save_video(raw, first, res["kept"], fps, k_ms, os.path.join(out, a.save_video), progress=steps.bar("video"))
    print("\n" + report)
    print(f"\noutput written to {out}{os.sep}   (total time {Steps._clock(time.time() - steps.t_start)})")

    if not a.no_viewer:
        if not res["kept"]:
            print("viewer : no tracks to show")
        elif can_open_window():
            print("viewer : opening (close the window to finish)")
            info_line = (f"{os.path.basename(a.video)}   ·   frames {first}-{end - 1}   ·   {fps:g} fps   ·   "
                         + (f"{a.um_per_px:g} µm/px" if a.um_per_px else "pixels only"))
            size_headline = np.unique(np.concatenate(list(res["headline_by_size"].values())))
            show_viewer(raw, first, res["kept"], fps, k_ms, size_headline, a.source_x, res["budget"],
                        a.um_per_px, a.scale_err, (res.get("budget_all_launch"), res.get("budget_all_avg")),
                        res.get("extremes"), info_line, budgets_by_size=res["budget_by_size"],
                        n_first=a.n_first)
        else:
            print("viewer : no display available - use --save-video to get the tracking as a video")


if __name__ == "__main__":
    main()
