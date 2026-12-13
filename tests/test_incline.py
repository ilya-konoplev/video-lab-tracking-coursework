"""Проверки наклонной плоскости на видео с известной траекторией."""
from __future__ import annotations

from copy import deepcopy
import csv
import json
from math import cos, radians, sin, sqrt
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src import incline
from tests import incline_reference


CLEAN = "incline_clean_accelerating.mp4"
DECELERATING = "incline_clean_decelerating.mp4"
DEGRADED = "incline_degraded.mp4"


def friction(acceleration_m_s2, angle_deg, g_m_s2):
    angle_rad = radians(angle_deg)
    return (g_m_s2 * sin(angle_rad) - acceleration_m_s2) / (g_m_s2 * cos(angle_rad))


def finite_difference(function, value, step):
    return (function(value + step) - function(value - step)) / (2 * step)


class InclineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workspace = cls.enterClassContext(tempfile.TemporaryDirectory(prefix="incline-test-"))
        cls.inbox = Path(workspace) / "videos"
        cls.outdir = Path(workspace) / "results"
        cls.reference = incline_reference.make_suite(cls.inbox)
        measurements_path = cls.inbox / "measurements.json"
        cls.measurements = json.loads(measurements_path.read_text(encoding="utf-8"))
        batch_measurements = deepcopy(cls.measurements)

        def add_case(stem, notes):
            target = f"incline_{stem}.mp4"
            shutil.copyfile(cls.inbox / CLEAN, cls.inbox / target)
            batch_measurements[target] = notes

        clean = cls.measurements[CLEAN]
        ruler_path = cls.inbox / "ruler.json"
        ruler_path.write_text(json.dumps(clean["ruler"]), encoding="utf-8")
        add_case("ruler_file", dict(clean, ruler=ruler_path.name))
        add_case("missing_angle", {"ruler": clean["ruler"]})
        add_case("missing_ruler", {"angle_deg": clean["angle_deg"]})
        reversed_ruler = dict(clean["ruler"], points_px=clean["ruler"]["points_px"][::-1])
        add_case("reversed_axis", dict(clean, ruler=reversed_ruler))
        add_case("negative_mu", dict(clean, angle_deg=2.0))
        add_case("invalid_angle", dict(clean, angle_deg=90.0))
        add_case("invalid_fps", dict(clean, fps=0.0))
        add_case("invalid_g", dict(clean, g_m_s2="9.81"))
        add_case("invalid_ruler", dict(clean, ruler=dict(clean["ruler"], length_m=0.0)))
        add_case("coincident_ruler", dict(clean, ruler=dict(clean["ruler"],
                                                           points_px=[clean["ruler"]["points_px"][0]] * 2)))
        invalid_ruler_path = cls.inbox / "invalid_ruler.json"
        invalid_ruler_path.write_text("[]", encoding="utf-8")
        add_case("invalid_ruler_file", dict(clean, ruler=invalid_ruler_path.name))
        corrupt = "incline_corrupt.mp4"
        (cls.inbox / corrupt).write_bytes(b"not a video")
        batch_measurements[corrupt] = clean
        measurements_path.write_text(json.dumps(batch_measurements), encoding="utf-8")

        result = subprocess.run(
            [sys.executable, "-B", "-m", "src.process_inbox", "--inbox", str(cls.inbox),
             "--outdir", str(cls.outdir), "--source", "synthetic"],
            cwd=Path(incline.__file__).resolve().parents[1],
            check=False, capture_output=True, text=True, timeout=90,
        )
        if result.returncode:
            raise AssertionError(f"process_inbox exit {result.returncode}\n{result.stdout}\n{result.stderr}")
        with (cls.outdir / "summary.csv").open(encoding="utf-8", newline="") as file:
            cls.rows = {row["video"]: row for row in csv.DictReader(file)}

    def read_report(self, name):
        path = self.outdir / self.rows[name]["report"]
        self.assertTrue(path.is_file(), path)
        return json.loads(path.read_text(encoding="utf-8")), path.parent

    def assert_artifacts(self, directory, report, reference):
        plot = cv2.imread(str(directory / "incline_fit.png"))
        self.assertIsNotNone(plot, directory)
        self.assertGreater(plot.std(), 1)
        with (directory / "incline_track.csv").open(encoding="utf-8", newline="") as file:
            track = list(csv.DictReader(file))
        self.assertEqual(len(track), reference["frames"])
        observed_missing = []
        for index, frame in enumerate(track):
            self.assertEqual(int(frame["frame"]), index)
            self.assertAlmostEqual(float(frame["t"]), index / reference["capture_fps"], places=12)
            self.assertNotEqual(frame["s_fit_m"], "")
            if frame["x_px"] == "":
                observed_missing.append(index)
                for column in ("y_px", "s_m", "residual_m"):
                    self.assertEqual(frame[column], "")
            else:
                self.assertAlmostEqual(float(frame["s_m"]) - float(frame["s_fit_m"]),
                                       float(frame["residual_m"]), places=12)
        self.assertEqual(observed_missing, reference["missing_frames"])
        self.assertEqual(report["longest_gap_frames"], 3 if observed_missing else 0)

    def test_batch_recovers_signed_acceleration_and_friction(self):
        for name, reference in self.reference.items():
            with self.subTest(video=name):
                row = self.rows[name]
                self.assertEqual(row["model"], "incline")
                self.assertEqual(row["source"], "synthetic")
                self.assertEqual(row["status"], "ok", row["reason"])
                report, directory = self.read_report(name)
                self.assertEqual(report["source"], "synthetic")
                self.assertEqual(report["status"], "ok")
                self.assertEqual(row["g_m_s2"], "")
                acceleration = float(row["acceleration_m_s2"])
                mu = float(row["mu"])
                self.assertEqual(report["acceleration_m_s2"], acceleration)
                self.assertEqual(report["mu"], mu)
                self.assertAlmostEqual(acceleration, reference["a_m_s2"],
                                       delta=reference["a_tolerance_m_s2"])
                self.assertAlmostEqual(mu, reference["mu_k"], delta=reference["mu_tolerance"])
                self.assertEqual(int(row["frames"]), reference["frames"])
                self.assertEqual(int(row["valid_frames"]),
                                 reference["frames"] - len(reference["missing_frames"]))
                self.assertEqual(report["fps"], reference["capture_fps"])
                self.assertEqual(report["container_fps"], reference["container_fps"])
                self.assertEqual(report["fps_source"], "override" if name == DEGRADED else "container")
                self.assertEqual(report["valid_frames"], int(row["valid_frames"]))
                self.assertTrue(report["fit"])
                if name == DECELERATING:
                    self.assertLess(acceleration, 0.0)
                    self.assertGreater(report["fit_diagnostics"]["initial_velocity_m_s"], 0.0)
                    self.assertGreater(report["fit_diagnostics"]["final_velocity_m_s"], 0.0)
                self.assert_artifacts(directory, report, reference)

    def test_batch_preserves_ruler_json_and_status_compatibility(self):
        self.assertEqual(self.rows["incline_ruler_file.mp4"]["status"], "ok")
        self.assertEqual(self.rows["incline_ruler_file.mp4"]["mu"], self.rows[CLEAN]["mu"])
        for stem in ("missing_angle", "missing_ruler", "reversed_axis", "negative_mu",
                     "invalid_angle", "invalid_fps", "invalid_g", "invalid_ruler", "coincident_ruler",
                     "invalid_ruler_file", "corrupt"):
            with self.subTest(case=stem):
                name = f"incline_{stem}.mp4"
                row = self.rows[name]
                if stem.startswith("missing"):
                    status = "needs_measurement"
                elif stem in {"reversed_axis", "negative_mu"}:
                    status = "unusable"
                else:
                    status = "error"
                self.assertEqual(row["status"], status, row["reason"])
                self.assertTrue(row["reason"].strip())
                self.assertEqual(row["mu"], "")
                if status != "error":
                    report, _ = self.read_report(name)
                    self.assertEqual(report["status"], status)
                    self.assertIsNone(report["mu"])
        self.assertEqual(self.rows["incline_missing_angle.mp4"]["acceleration_m_s2"],
                         self.rows[CLEAN]["acceleration_m_s2"])
        self.assertEqual(self.rows["incline_missing_ruler.mp4"]["acceleration_m_s2"], "")

    def test_result_sensitivity_to_length_fps_and_angle(self):
        clean = self.measurements[CLEAN]
        baseline, _ = self.read_report(CLEAN)
        acceleration = baseline["acceleration_m_s2"]
        g_m_s2 = clean["g_m_s2"]
        angle_deg = clean["angle_deg"]
        length_factor = 1.15
        fps_factor = 1.2
        cases = (
            ("length", dict(clean, ruler=dict(clean["ruler"],
                                              length_m=clean["ruler"]["length_m"] * length_factor)),
             acceleration * length_factor, angle_deg),
            ("fps", dict(clean, fps=baseline["fps"] * fps_factor),
             acceleration * fps_factor**2, angle_deg),
            ("angle", dict(clean, angle_deg=angle_deg + 5.0), acceleration, angle_deg + 5.0),
        )
        for quantity, inputs, expected_acceleration, expected_angle in cases:
            with self.subTest(quantity=quantity):
                _, result = incline.analyze_video(self.inbox / CLEAN, **inputs)
                self.assertEqual(result["status"], "ok", result.get("reason"))
                self.assertAlmostEqual(result["acceleration_m_s2"], expected_acceleration, places=10)
                self.assertAlmostEqual(result["mu"],
                                       friction(expected_acceleration, expected_angle, g_m_s2), places=10)

    def test_uncertainty_budget_against_finite_differences(self):
        clean, _ = self.read_report(CLEAN)
        unknown = clean["uncertainty"]
        self.assertCountEqual(unknown["missing_sources"], ("ruler_length", "ruler_clicks", "fps", "angle", "g"))
        self.assertIsNone(unknown["mu_unc_combined"])
        for source in unknown["missing_sources"]:
            self.assertIsNone(unknown["contributions_to_mu"][source])
        self.assertEqual(unknown["mu_unc_partial"], unknown["contributions_to_mu"]["fit"])
        self.assertGreater(unknown["mu_unc_partial"], 0)

        report, directory = self.read_report(DEGRADED)
        budget = report["uncertainty"]
        measurements = self.measurements[DEGRADED]
        ruler = measurements["ruler"]
        length = ruler["length_m"]
        points = np.asarray(ruler["points_px"])
        pixels = np.linalg.norm(points[1] - points[0])
        fps = measurements["fps"]
        angle = measurements["angle_deg"]
        g = measurements["g_m_s2"]
        a = report["acceleration_m_s2"]
        with (directory / "incline_track.csv").open(encoding="utf-8", newline="") as file:
            observations = [(float(row["t"]), float(row["s_m"])) for row in csv.DictReader(file) if row["s_m"]]
        t, position = np.asarray(observations).T
        design = np.column_stack((np.ones_like(t), t, t**2 / 2))
        coefficients, *_ = np.linalg.lstsq(design, position, rcond=None)
        residuals = position - design @ coefficients
        sample_variance = (residuals @ residuals) / (len(t) - design.shape[1])
        fit_acceleration_sigma = sqrt(sample_variance * np.linalg.inv(design.T @ design)[2, 2])
        self.assertAlmostEqual(a, coefficients[2], places=10)

        inputs = {
            "fit": (lambda trial: friction(trial, angle, g), a, fit_acceleration_sigma),
            "ruler_length": (lambda trial: friction(a * trial / length, angle, g),
                             length, ruler["length_unc_m"]),
            "ruler_clicks": (lambda trial: friction(a * pixels / trial, angle, g),
                             pixels, sqrt(2) * ruler["click_unc_px"]),
            "fps": (lambda trial: friction(a * (trial / fps)**2, angle, g),
                    fps, fps * measurements["fps_rel_unc"]),
            "angle": (lambda trial: friction(a, trial, g), angle, measurements["angle_unc_deg"]),
            "g": (lambda trial: friction(a, angle, trial), g, measurements["g_unc_m_s2"]),
        }
        expected = {}
        for name, (response, measured, standard_uncertainty) in inputs.items():
            derivative = finite_difference(response, measured, step=1e-5 * measured)
            expected[name] = abs(derivative) * standard_uncertainty
            with self.subTest(source=name):
                self.assertAlmostEqual(budget["contributions_to_mu"][name], expected[name], places=10)
        self.assertEqual(budget["missing_sources"], [])
        combined = sqrt(sum(term**2 for term in expected.values()))
        self.assertAlmostEqual(budget["mu_unc_combined"], combined, places=10)
        self.assertAlmostEqual(budget["mu_unc_partial"], combined, places=10)

    def test_selected_window_keeps_original_frame_indices(self):
        track, report = incline.analyze_video(self.inbox / CLEAN, **self.measurements[CLEAN],
                                              start_s=0.1, end_s=0.75)
        self.assertEqual(report["status"], "ok", report.get("reason"))
        self.assertEqual(report["start_frame"], 6)
        self.assertEqual(report["end_frame_exclusive"], 45)
        self.assertEqual(track.frame.tolist(), list(range(6, 45)))
        self.assertAlmostEqual(track.t.iloc[0], 6 / report["fps"], places=12)
        self.assertAlmostEqual(track.t.iloc[-1], 44 / report["fps"], places=12)

    def test_discontinuous_or_reversing_motion_is_unusable(self):
        with tempfile.TemporaryDirectory(prefix="incline-discontinuity-") as workspace:
            folder = Path(workspace)
            long_gap = folder / "long_gap.mp4"
            with patch.object(incline_reference, "MISSING_FRAMES", tuple(range(14, 32))):
                inputs, _ = incline_reference._make_case(long_gap, 1.5, 0.2,
                                                        direction=1, degraded=True)
            reversal = folder / "reversal.mp4"
            reverse_inputs, _ = incline_reference._make_case(reversal, -1.9, 0.65, direction=1)
            for path, options in ((long_gap, inputs), (reversal, reverse_inputs)):
                with self.subTest(case=path.stem):
                    _, result = incline.analyze_video(path, **options)
                    self.assertEqual(result["status"], "unusable", result.get("reason"))
                    self.assertTrue(result["reason"].strip())
                    self.assertIsNone(result["mu"])
                    if path == long_gap:
                        self.assertEqual(result["longest_gap_frames"], 18)
                        self.assertEqual(result["valid_frames"], 31)


if __name__ == "__main__":
    unittest.main()
