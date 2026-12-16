import csv
import os
import tempfile
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from eject_velocity import (
    SOURCE_HOLE_DIAMETER_MM,
    build_parser,
    detect_source_and_scale,
    error_budget,
    expand_time_window,
    experiment_id_from_path,
    load_colleague_windows,
    particle_diameter_mm,
    particle_size_band,
    select_first_wave_by_size,
    select_observed_window_by_size,
    select_size_headlines,
    write_budget_csv,
    write_outputs,
)


class SourceCalibrationTests(unittest.TestCase):
    def test_detects_aperture_center_and_calibrates_from_major_axis(self):
        frame = np.full((512, 1088), 25, dtype=np.uint8)
        cv2.ellipse(frame, (36, 256), (11, 58), 0, 0, 360, 60, 3)
        cv2.ellipse(frame, (36, 256), (8, 55), 0, 0, 360, 4, -1)

        result = detect_source_and_scale(np.stack([frame] * 3))

        self.assertAlmostEqual(result["source_x"], 36, delta=3)
        self.assertAlmostEqual(result["source_y"], 256, delta=8)
        self.assertAlmostEqual(result["major_diameter_px"], 110, delta=2)
        self.assertAlmostEqual(
            result["um_per_px"],
            SOURCE_HOLE_DIAMETER_MM * 1000 / result["major_diameter_px"],
        )

    def test_does_not_fall_back_when_no_hole_is_detected(self):
        frames = np.zeros((2, 512, 1088), dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "could not consistently detect"):
            detect_source_and_scale(frames)

    def test_source_and_scale_default_to_automatic(self):
        args = build_parser().parse_args(["video.avi"])

        self.assertIsNone(args.source_x)
        self.assertIsNone(args.um_per_px)
        self.assertFalse(args.parallel)

    def test_parallel_mode_is_an_explicit_cli_switch(self):
        args = build_parser().parse_args(["video.avi", "--parallel"])

        self.assertTrue(args.parallel)

    def test_analysis_defaults_to_800_frames_and_can_use_the_full_video(self):
        parser = build_parser()

        self.assertEqual(parser.parse_args(["video.avi"]).end, 800)
        self.assertEqual(parser.parse_args(["video.avi", "--end", "1200"]).end, 1200)
        self.assertIsNone(parser.parse_args(["video.avi", "--full-video"]).end)


class SizeSpecificHeadlineTests(unittest.TestCase):
    def test_strict_size_boundaries_and_missing_sizes(self):
        self.assertEqual(particle_size_band(0.999), "small")
        self.assertEqual(particle_size_band(1), "middle")
        self.assertEqual(particle_size_band(2), "middle")
        self.assertEqual(particle_size_band(2.001), "large")
        self.assertIsNone(particle_size_band(None))
        self.assertIsNone(particle_size_band(np.nan))
        self.assertAlmostEqual(particle_diameter_mm(1, 1000), 2.354820045)
        self.assertIsNone(particle_diameter_mm(1, 0))

    def test_selects_first_n_independently_for_each_stable_size_group(self):
        kept = [
            (None, {"launch_frame": 5, "launch_speed": 5, "size_band": "small"}),
            (None, {"launch_frame": 1, "launch_speed": 8, "size_band": "large"}),
            (None, {"launch_frame": 3, "launch_speed": 6, "size_band": "small"}),
            (None, {"launch_frame": 0, "launch_speed": 9, "size_band": "small", "outlier": True}),
            (None, {"launch_frame": 2, "launch_speed": 7, "size_band": "middle"}),
            (None, {"launch_frame": 4, "launch_speed": 4, "size_band": "large"}),
            (None, {"launch_frame": 6, "launch_speed": 3, "size_band": None}),
        ]

        selected = select_size_headlines(kept, 2)

        self.assertEqual(selected["small"].tolist(), [2, 0])
        self.assertEqual(selected["large"].tolist(), [1, 5])

    def test_first_wave_window_includes_eligible_particles_and_excludes_late_launches(self):
        kept = [
            (None, {"launch_frame": 1, "launch_speed": 5, "size_band": "small"}),
            (None, {"launch_frame": 2, "launch_speed": 4, "size_band": "large"}),
            (None, {"launch_frame": 3, "launch_speed": 6, "size_band": "small"}),
            (None, {"launch_frame": 4, "launch_speed": 3, "size_band": "large"}),
            (None, {"launch_frame": 2, "launch_speed": 7, "size_band": "small", "outlier": True}),
        ]

        wave_end, selected = select_first_wave_by_size(kept, np.array([0, 2]))
        no_wave_end, no_wave = select_first_wave_by_size(kept, np.array([], dtype=int))

        self.assertEqual(wave_end, 3)
        self.assertEqual(selected["small"].tolist(), [0, 2])
        self.assertEqual(selected["large"].tolist(), [1])
        self.assertIsNone(no_wave_end)
        self.assertEqual(no_wave["small"].tolist(), [])
        self.assertEqual(no_wave["large"].tolist(), [])

    def test_first_wave_with_no_large_particles_keeps_large_group_empty(self):
        kept = [
            (None, {"launch_frame": 1, "launch_speed": 5, "size_band": "small"}),
            (None, {"launch_frame": 3, "launch_speed": 1, "size_band": "small"}),
            (None, {"launch_frame": 4, "launch_speed": 8, "size_band": "large"}),
        ]

        wave_end, selected = select_first_wave_by_size(kept, np.array([0]))

        self.assertEqual(wave_end, 1)
        self.assertEqual(selected["small"].tolist(), [0])
        self.assertEqual(selected["large"].tolist(), [])

    def test_colleague_window_expands_total_width_by_half_and_selects_observed_points(self):
        expanded = expand_time_window(0.010, 0.014)
        self.assertAlmostEqual(expanded[0], 0.009)
        self.assertAlmostEqual(expanded[1], 0.015)
        self.assertEqual(experiment_id_from_path("/data/Exp.23_sample.avi"), 23)

        kept = [
            (np.array([[0, 0, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=float),
             {"size_band": "small", "launch_speed": 5, "outlier": False}),
            (np.array([[5, 0, 0, 0, 0], [6, 0, 0, 0, 0]], dtype=float),
             {"size_band": "large", "launch_speed": 4, "outlier": False}),
            (np.array([[8, 0, 0, 0, 0], [9, 0, 0, 0, 0]], dtype=float),
             {"size_band": "small", "launch_speed": 3, "outlier": False}),
            (np.array([[2, 0, 0, 0, 0], [3, 0, 0, 0, 0]], dtype=float),
             {"size_band": "small", "launch_speed": 8, "outlier": True}),
        ]

        selected = select_observed_window_by_size(kept, 101, 105, frame_offset=100)

        self.assertEqual(selected["small"].tolist(), [0])
        self.assertEqual(selected["large"].tolist(), [1])

    def test_loads_colleague_windows_csv_by_experiment_id(self):
        with tempfile.TemporaryDirectory() as out:
            path = os.path.join(out, "windows.csv")
            with open(path, "w", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["experiment_id", "start_seconds", "end_seconds"])
                writer.writerow([23, 0.0144, 0.0161])

            self.assertEqual(load_colleague_windows(path), {23: (0.0144, 0.0161)})

    def test_budget_csv_reports_both_size_groups_and_all_size_reference(self):
        def budget(mean):
            return {
                "n": 2, "lf0": 1, "lf1": 5, "mean": mean, "stat": 0.1, "drag": 0.2,
                "mean_ms": mean * 2, "stat_ms": 0.2, "drag_ms": 0.4, "scale_ms": 0.3,
                "total_ms": 0.6, "rel_ms": 0.5, "median_ms": mean * 2, "sd_ms": 0.3,
            }

        small, large, first_wave_small, first_wave_large, colleague_small, colleague_large, all_size = (
            budget(1), budget(2), budget(4), budget(5), budget(6), budget(7), budget(3)
        )
        args = SimpleNamespace(video="test.avi", start=0, um_per_px=250, scale_err=0.05,
                               n_first=10, append_to=None)
        res = {
            "budget_by_size": {"small": small, "large": large},
            "first_wave_end_frame": 3.25,
            "budget_first_wave_by_size": {
                "small": first_wave_small, "large": first_wave_large,
            },
            "colleague_window": {
                "start_s": 0.0144, "end_s": 0.0161,
                "expanded_start_s": 0.013975, "expanded_end_s": 0.016525,
            },
            "budget_colleague_window_by_size": {
                "small": colleague_small, "large": colleague_large,
            },
            "null": 0,
            "kept": [],
            "budget_all_launch": None,
            "budget_all_avg": None,
            "extremes": None,
        }

        with tempfile.TemporaryDirectory() as out:
            write_budget_csv(all_size, res, args, out, 10000, 0.002, 10)
            with open(os.path.join(out, "ejection_velocity.csv"), newline="") as fh:
                reader = csv.DictReader(fh)
                row = next(reader)

            self.assertEqual(row["small_n"], "2")
            self.assertEqual(row["small_ejection_m_per_s"], "2.00")
            self.assertEqual(row["large_ejection_m_per_s"], "4.00")
            self.assertEqual(row["first_wave_end_frame"], "3.25")
            self.assertEqual(row["first_wave_small_ejection_m_per_s"], "8.00")
            self.assertEqual(row["first_wave_large_ejection_m_per_s"], "10.00")
            self.assertEqual(row["colleague_window_start_s"], "0.014400")
            self.assertEqual(row["colleague_window_1_5x_end_s"], "0.016525")
            self.assertEqual(row["colleague_window_small_ejection_m_per_s"], "12.00")
            self.assertEqual(row["colleague_window_large_ejection_m_per_s"], "14.00")
            self.assertEqual(row["all_size_first_ejection_m_per_s"], "6.00")
            self.assertNotIn("ejection_m_per_s", row)

    def test_append_rejects_an_old_ejection_velocity_header(self):
        args = SimpleNamespace(video="test.avi", start=0, um_per_px=250, scale_err=0.05,
                               n_first=10, append_to="")
        budget = {
            "n": 0, "lf0": np.nan, "lf1": np.nan, "mean": np.nan, "stat": np.nan, "drag": np.nan,
            "mean_ms": np.nan, "stat_ms": np.nan, "drag_ms": np.nan, "scale_ms": np.nan,
            "total_ms": np.nan, "rel_ms": np.nan, "median_ms": np.nan, "sd_ms": np.nan,
        }
        res = {"budget_by_size": {}, "null": None, "kept": [], "extremes": None}

        with tempfile.TemporaryDirectory() as out:
            append_path = os.path.join(out, "old.csv")
            with open(append_path, "w", newline="") as fh:
                csv.writer(fh).writerow(["video", "frames", "ejection_m_per_s"])
            args.append_to = append_path

            with self.assertRaisesRegex(ValueError, "incompatible header"):
                write_budget_csv(budget, res, args, out, 10000, 0.002, 10)

    def test_report_and_summary_expose_both_size_headline_cohorts(self):
        bands = [("small", 0.8, 400), ("small", 0.9, 500),
                 ("large", 2.2, 800), ("large", 2.5, 1000)]
        kept = []
        for i, (band, diameter, speed) in enumerate(bands):
            track = np.array([[i, 100 - i, 20 + i, 5, 1],
                              [i + 1, 99 - i, 21 + i, 5, 1]], dtype=float)
            fit = {
                "launch_frame": float(i + 1), "launch_speed": speed, "launch_speed_se": 1.0,
                "source_y": 100.0, "path": 100.0, "speed": speed - 10, "speed_se": 1.0,
                "size_sigma_px": 1.0, "size_mm": diameter, "size_band": band,
                "size_phi": -0.5 if band == "small" else 1.0,
                "vx": 1.0, "vy": -1.0, "angle": 45.0, "rms": 0.2,
                "outlier": False, "why": "",
            }
            kept.append((track, fit))

        args = SimpleNamespace(
            video="test.avi", start=0, um_per_px=250, scale_err=0.05, source_x=20,
            source_auto=False, scale_auto=False, auto_calibration=None, avg_until=None,
            n_first=2, colleague_windows_csv="windows.csv",
        )
        res = {
            "kept": kept, "bulk": None, "bm": np.zeros((2, 3)), "wave": np.array([], dtype=int),
            "first_wave_end_frame": 3.0, "first_wave_by_size": {
                "small": np.array([0, 1]), "large": np.array([2]),
            },
            "colleague_window": {
                "start_s": 0.01, "end_s": 0.02,
                "expanded_start_s": 0.00875, "expanded_end_s": 0.02125,
            },
            "colleague_window_by_size": {
                "small": np.array([0]), "large": np.array([2]),
            },
            "headline": np.array([0, 1]), "headline_by_size": {
                "small": np.array([0, 1]), "large": np.array([2, 3]),
            },
            "drag": {"kappa": 0.0, "kappa_se": np.nan, "n": 0, "accel": 0.0, "corr": 0.0,
                     "corr_se": 0.0, "path": 100.0},
            "null": None, "short_dropped": 0, "null_short": 0, "chance_cut": 0.0,
            "chance_src": "test", "vmin": 1.0, "vmax": 10.0, "v_acc": 1.0, "dir_txt": "up",
            "n_detect": 4, "n_tracklets": 4,
        }
        k_ms = 10000 * 250e-6
        res["budget"] = error_budget(res, args, k_ms, res["headline"])
        res["budget_by_size"] = {
            band: error_budget(res, args, k_ms, indices)
            for band, indices in res["headline_by_size"].items()
        }
        res["budget_first_wave_by_size"] = {
            band: error_budget(res, args, k_ms, indices)
            for band, indices in res["first_wave_by_size"].items()
        }
        res["budget_colleague_window_by_size"] = {
            band: error_budget(res, args, k_ms, indices)
            for band, indices in res["colleague_window_by_size"].items()
        }

        with tempfile.TemporaryDirectory() as out:
            report = write_outputs(res, args, out, 0, 10000, k_ms, 10)
            with open(os.path.join(out, "summary.csv"), newline="") as fh:
                rows = list(csv.DictReader(fh))

        self.assertIn("SMALL (<1 mm) initial ejection velocity", report)
        self.assertIn("LARGE (>2 mm) initial ejection velocity", report)
        self.assertIn("FIRST-WAVE-BOUNDED SIZE-SPECIFIC RESULTS", report)
        self.assertIn("absolute frame 3.00", report)
        self.assertIn("COLLEAGUE-OBSERVATION-WINDOW COMPARISON", report)
        self.assertIn("0.008750-0.021250 s", report)
        self.assertIn("SECONDARY ALL-SIZE COMPARISON", report)
        self.assertEqual([row["first_small_n"] for row in rows], ["1", "1", "0", "0"])
        self.assertEqual([row["first_large_n"] for row in rows], ["0", "0", "1", "1"])
        self.assertEqual([row["first_wave_small_n"] for row in rows], ["1", "1", "0", "0"])
        self.assertEqual([row["first_wave_large_n"] for row in rows], ["0", "0", "1", "0"])
        self.assertEqual([row["colleague_window_small_n"] for row in rows], ["1", "0", "0", "0"])
        self.assertEqual([row["colleague_window_large_n"] for row in rows], ["0", "0", "1", "0"])


if __name__ == "__main__":
    unittest.main()
