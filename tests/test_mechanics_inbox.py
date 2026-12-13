"""Сквозная проверка пакетного запуска на видео с независимым эталоном."""
from __future__ import annotations

from copy import deepcopy
import csv
import json
from math import cos, hypot, isfinite, pi
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import cv2
import numpy as np
import pandas as pd

from tests.mechanics_reference import make_suite


UNITS = {
    "g_m_s2": "m/s²", "acceleration_m_s2": "m/s²", "period_s": "s",
    "stiffness_n_m": "N/m", "mu": "1", "restitution": "1",
    "restitution_height": "1", "restitution_time": "1", "reynolds": "1",
    "vx_m_s": "m/s", "launch_vy_m_s": "m/s", "launch_speed_m_s": "m/s",
    "launch_angle_deg": "°", "velocity1_before_m_s": "m/s", "velocity2_before_m_s": "m/s",
    "velocity1_after_m_s": "m/s", "velocity2_after_m_s": "m/s",
    "momentum_before_kg_m_s": "kg·m/s", "momentum_after_kg_m_s": "kg·m/s",
    "momentum_change_kg_m_s": "kg·m/s", "frequency_in_hz": "Hz", "frequency_anti_hz": "Hz",
    "beat_period_s": "s", "coupling": "1", "terminal_speed_m_s": "m/s", "viscosity_pa_s": "Pa·s",
    "momentum_change_abs_kg_m_s": "kg·m/s", "relative_momentum_change": "1",
    "period_in_s": "s", "period_anti_s": "s",
}

FIT_COLUMNS = {
    "fall": ("y_fit_m",), "bounce": ("y_fit_m",), "incline": ("s_fit_m",),
    "pendulum": ("coordinate_fit_px",), "spring": ("coordinate_fit_px",),
    "projectile": ("x_fit_m", "y_fit_m"), "atwood": ("y_down_fit_m",), "stokes": ("y_down_fit_m",),
    "collision": ("s1_fit_m", "s2_fit_m"), "coupled": ("q_in_fit_px", "q_anti_fit_px"),
}


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, values):
    path.write_text(json.dumps(values), encoding="utf-8")


def _make_noncanonical_video(path, centers, *, fps=60, count=60):
    """Траектория задаётся непосредственно в пикселях без ядра проекта."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (480, 480))
    if not writer.isOpened():
        raise OSError(f"Не удалось записать {path}")
    try:
        for i in range(count):
            frame = np.full((480, 480, 3), 47, dtype=np.uint8)
            for center, color in zip(centers(i / fps), ((35, 229, 182), (230, 35, 10))):
                xy = tuple(round(value) for value in center)
                cv2.circle(frame, xy, 12, color, -1, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()


def _add_boundary_cases(inbox, settings):
    def clone(stem, base, remove=(), **changes):
        original = f"{base}.mp4"
        name = f"{stem}.mp4"
        options = deepcopy(settings[original])
        for key in remove:
            options.pop(key)
        options.update(changes)
        shutil.copyfile(inbox / original, inbox / name)
        settings[name] = options
        return options

    clone("projectile_no_launch", "projectile_clean_right", remove=("launch_s",))
    clone("projectile_trimmed", "projectile_clean_right", start_s=.22)
    clone("atwood_no_pulley", "atwood_clean_down", remove=("pulley_equivalent_mass_kg",))
    clone("atwood_wrong_mass_order", "atwood_clean_down", mass1_kg=.14, mass2_kg=.19)
    clone("atwood_near_equal", "atwood_clean_down", mass1_kg=.18001, mass2_kg=.18,
          mass1_unc_kg=.001, mass2_unc_kg=.001)
    clone("collision_no_mass", "collision_clean", remove=("mass2_kg",))
    clone("collision_resolved_loss", "collision_degraded_loss", mass1_unc_kg=.0005, mass2_unc_kg=.0005)
    clone("collision_overlap", "collision_clean", after_s=[.40, .80])
    reversed_axis = clone("collision_reverse_axis", "collision_clean")
    reversed_axis["ruler"]["points_px"].reverse()
    _write_json(inbox / "blue.json", {"hsv_lo": [95, 90, 60], "hsv_hi": [135, 255, 255]})
    _write_json(inbox / "yellow.json", {"hsv_lo": [25, 70, 70], "hsv_hi": [50, 255, 255]})
    clone("collision_relabel", "collision_clean", mass1_kg=.22, mass2_kg=.17,
          ball1_config="blue.json", ball2_config="yellow.json")
    clone("collision_near_zero_momentum", "collision_clean", mass1_kg=.17, mass2_kg=.17 * .83 / .35)
    clone("coupled_short", "coupled_clean", end_s=3.8)
    clone("coupled_scaled", "coupled_clean", fps=15, fps_rel_unc=.01)
    clone("stokes_window_overrun", "stokes_clean", end_s=9)
    clone("stokes_high_re", "stokes_clean", fluid_density_kg_m3=2300)
    clone("stokes_narrow_vessel", "stokes_clean", vessel_width_m=.10)

    projectile = clone("projectile_scaled", "projectile_clean_right", fps=30, fps_rel_unc=.01)
    projectile["ruler"]["length_m"] *= 1.125
    projectile["ruler"]["length_unc_m"] = .002
    for mark in ("start_s", "end_s", "launch_s"):
        projectile[mark] *= 2
    clone("projectile_window_reference", "projectile_clean_right", end_s=.90)
    awkward = clone("projectile_rescaled_bounds", "projectile_window_reference", fps=75)
    for mark in ("start_s", "end_s", "launch_s"):
        awkward[mark] *= 60 / 75

    stokes = clone("stokes_scaled", "stokes_clean", fps=30, fps_rel_unc=.01,
                   diameter_unc_m=0, sphere_density_unc_kg_m3=1, fluid_density_unc_kg_m3=2, g_unc_m_s2=.01)
    stokes["ruler"].update(length_m=.025 * 1.125, length_unc_m=.00005, click_unc_px=.15)
    for mark in ("start_s", "end_s"):
        stokes[mark] *= 2

    collision = clone("collision_scaled", "collision_clean", fps=30, fps_rel_unc=.01)
    collision["ruler"]["length_m"] *= 1.125
    for mark in ("before_s", "after_s"):
        collision[mark] = [value * 2 for value in collision[mark]]

    name = "projectile_curved_x.mp4"
    _make_noncanonical_video(inbox / name, lambda t: ((70 + 100 * t + 120 * t**2, 230 - 250 * t + 300 * t**2),))
    settings[name] = {"ruler": {"points_px": [[100, 440], [400, 440]], "length_m": 1},
                      "ruler_axis": "horizontal", "launch_s": 0}
    name = "stokes_accelerating.mp4"
    _make_noncanonical_video(inbox / name, lambda t: ((220, 80 + 20 * t + 170 * t**2),))
    settings[name] = dict(deepcopy(settings["stokes_clean.mp4"]), start_s=0, end_s=1)

    def close_modes(t):
        in_phase = 24 * cos(2 * pi * t)
        opposing = 21 * cos(2 * pi * 1.10 * t + .5)
        return (130 + in_phase + opposing, 195), (350 + in_phase - opposing, 195)

    name = "coupled_unresolved_split.mp4"
    _make_noncanonical_video(inbox / name, close_modes, fps=30, count=180)
    settings[name] = {}

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        # Переносим таблицу кадров в начало, чтобы после обрезки контейнер открывался.
        remuxed = inbox.parent / "faststart.mp4"
        subprocess.run([ffmpeg, "-v", "error", "-i", str(inbox / "pendulum_clean.mp4"),
                        "-c", "copy", "-movflags", "+faststart", str(remuxed)],
                       capture_output=True, check=True, timeout=30)
        data = remuxed.read_bytes()
        name = "pendulum_L60cm_truncated.mp4"
        (inbox / name).write_bytes(data[:len(data) * 65 // 100])
        settings[name] = {}


class MechanicsInboxTest(TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        inbox, cls.outdir = Path(directory.name) / "videos", Path(directory.name) / "results"
        cls.reference = make_suite(inbox)
        cls.settings = _json(inbox / "measurements.json")
        _add_boundary_cases(inbox, cls.settings)
        _write_json(inbox / "measurements.json", cls.settings)
        command = [sys.executable, "-m", "src.process_inbox", "--inbox", str(inbox),
                   "--outdir", str(cls.outdir), "--source", "synthetic"]
        outcome = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if outcome.returncode:
            raise AssertionError(f"{command!r}\n{outcome.stdout}\n{outcome.stderr}")
        with (cls.outdir / "summary.csv").open(encoding="utf-8", newline="") as file:
            cls.rows = {row["video"]: row for row in csv.DictReader(file)}

    def result(self, name):
        row = self.rows[name]
        manifest = self.outdir / row["result"]
        self.assertEqual(manifest, self.outdir / name / "result.json")
        result = _json(manifest)
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["video"], name)
        self.assertEqual(result["model"], name.split("_", 1)[0])
        self.assertEqual(result["source"], "synthetic")
        self.assertEqual(row["source"], result["source"])
        self.assertEqual(row["status"], result["status"])
        self.assertIsInstance(result["diagnostics"], dict)
        self.assertIsInstance(result["warnings"], list)
        self.assertTrue((self.outdir / row["report"]).is_file())
        if result["status"] != "ok":
            self.assertTrue(result["reason"].strip())
        for kind, relative in result["artifacts"].items():
            self.assertFalse(Path(relative).is_absolute())
            path = manifest.parent / relative
            self.assertTrue(path.resolve().is_relative_to(manifest.parent.resolve()))
            self.assertGreater(path.stat().st_size, 0)
            if kind == "plot":
                image = cv2.imread(str(path))
                self.assertIsNotNone(image)
                self.assertGreater(image.shape[0], 100)
                self.assertGreater(float(image.std()), 5)
        for key, quantity in result["quantities"].items():
            self.assertEqual(quantity["unit"], UNITS[key], key)
            self.assertTrue(isfinite(quantity["value"]), key)
            components = quantity["uncertainty_components"]
            known = [value for value in components.values() if value is not None]
            self.assertTrue(all(isfinite(value) and value >= 0 for value in known), key)
            if known:
                self.assertAlmostEqual(quantity["known_uncertainty"], hypot(*known), places=11, msg=key)
            else:
                self.assertIsNone(quantity["known_uncertainty"], key)
            if known and len(known) == len(components):
                self.assertEqual(quantity["standard_uncertainty"], quantity["known_uncertainty"], key)
            else:
                self.assertIsNone(quantity["standard_uncertainty"], key)
        return result

    def test_reference_batch(self):
        self.assertEqual(set(self.rows), set(self.settings))
        self.assertEqual(len({name.split("_", 1)[0] for name in self.reference}), 10)
        for name, reference in self.reference.items():
            with self.subTest(video=name):
                self.check_reference(name, reference)

    def check_reference(self, name, reference):
        result = self.result(name)
        self.assertEqual(result["status"], reference["status"], result["reason"])
        for key, target in reference["quantities"].items():
            value = result["quantities"][key]["value"]
            delta = value - target["value"]
            if key == "launch_angle_deg":
                delta = (delta + 180) % 360 - 180
            self.assertLessEqual(abs(delta), target["abs_tol"], f"{key}: {value=}, {target=}")
        if reference["status"] == "error":
            self.assertFalse(result["quantities"])
            self.assertFalse(result["artifacts"])
            return
        if reference["status"] == "ok":
            self.assertIn("plot", result["artifacts"])
        if result["model"] in ("incline", "pendulum", "spring"):
            self.assertIn("legacy_report", result["artifacts"])
        fps = reference["capture_fps"]
        time = result["time"]
        self.assertEqual(time["fps"], fps)
        self.assertEqual(time["container_fps"], reference["container_fps"])
        self.assertEqual(time["fps_source"], "override" if "fps" in self.settings[name] else "container")
        if reference["container_fps"] != fps:
            self.assertEqual(2 * reference["container_fps"], fps)
        options = self.settings[name]
        start = options.get("start_s", 0)
        end = options.get("end_s")
        if result["model"] == "collision":
            start, end = options["before_s"][0], options["after_s"][1]
        self.assertEqual(time["start_s"], start)
        self.assertEqual(time["end_s"], end)
        stop = end if end is not None else float("inf")
        indices = [i for i in range(reference["frames"]) if start <= i / fps < stop]
        expected_missing = set(indices).intersection(reference["missing_frames"])
        self.assertEqual(result["tracking"], {"frames": len(indices), "valid_frames": len(indices) - len(expected_missing)})
        self.assertEqual(int(self.rows[name]["frames"]), len(indices))
        self.assertEqual(int(self.rows[name]["valid_frames"]), len(indices) - len(expected_missing))
        track = pd.read_csv(self.outdir / name / result["artifacts"]["track"])
        self.assertEqual(track.frame.tolist(), indices)
        if result["status"] == "ok":
            for key in FIT_COLUMNS[result["model"]]:
                fitted = track[key].dropna()
                self.assertGreaterEqual(len(fitted), 8, key)
                self.assertTrue(np.isfinite(fitted).all(), key)
        if result["model"] == "projectile":
            for key, parameter in (("vx_m_s", "vx_m_s"), ("launch_vy_m_s", "vy_m_s")):
                self.assertGreater(result["quantities"][key]["value"] * reference["parameters"][parameter], 0)
        np.testing.assert_allclose(track.t, np.asarray(indices) / fps, rtol=0, atol=1e-14)
        columns = [key for key in track if key.startswith(("x", "y")) and "_px" in key
                   and "fit" not in key]
        self.assertTrue(columns)
        self.assertEqual(set(track.loc[track[columns].isna().any(axis=1), "frame"]), expected_missing)

    def test_rejects_bad_inputs_and_keeps_intermediate_quantities(self):
        cases = {
            "projectile_no_launch": ("needs_measurement", {"g_m_s2", "vx_m_s"}),
            "projectile_trimmed": ("needs_measurement", {"g_m_s2", "vx_m_s"}),
            "projectile_curved_x": ("unusable", set()),
            "atwood_no_pulley": ("needs_measurement", {"acceleration_m_s2"}),
            "atwood_wrong_mass_order": ("unusable", {"acceleration_m_s2"}),
            "atwood_near_equal": ("unusable", {"acceleration_m_s2"}),
            "collision_overlap": ("error", set()),
            "collision_no_mass": ("needs_measurement", {
                "restitution", "velocity1_before_m_s", "velocity2_before_m_s",
                "velocity1_after_m_s", "velocity2_after_m_s",
            }),
            "coupled_single_mode": ("needs_measurement", {"frequency_in_hz"}),
            "stokes_missing_diameter": ("needs_measurement", {"terminal_speed_m_s"}),
            "stokes_high_re": ("unusable", {"terminal_speed_m_s"}),
            "stokes_narrow_vessel": ("unusable", {"terminal_speed_m_s"}),
            "stokes_accelerating": ("unusable", set()),
        }
        dependent = {"launch_speed_m_s", "launch_angle_deg", "g_m_s2", "momentum_before_kg_m_s",
                     "momentum_after_kg_m_s", "momentum_change_kg_m_s", "beat_period_s", "coupling",
                     "frequency_anti_hz", "viscosity_pa_s"}
        for stem, (status, available) in cases.items():
            with self.subTest(video=stem):
                result = self.result(f"{stem}.mp4")
                self.assertEqual(result["status"], status, result["reason"])
                quantities = set(result["quantities"])
                self.assertTrue(available <= quantities, result)
                self.assertFalse(quantities.intersection(dependent - available), result)
        overrun = self.result("stokes_window_overrun.mp4")
        self.assertEqual(overrun["status"], "unusable")
        self.assertIn("конца участка", overrun["reason"])
        self.assertFalse(overrun["quantities"])
        short = self.result("coupled_short.mp4")
        self.assertIn(short["status"], {"unusable", "needs_measurement"})
        self.assertFalse(set(short["quantities"]).intersection({"beat_period_s", "coupling"}))
        split = self.result("coupled_unresolved_split.mp4")
        self.assertEqual(split["status"], "needs_measurement", split["reason"])
        for key, target in (("frequency_in_hz", 1), ("frequency_anti_hz", 1.10)):
            self.assertLessEqual(abs(split["quantities"][key]["value"] - target), .005 * target)
        self.assertFalse(set(split["quantities"]).intersection({"beat_period_s", "coupling"}))
        self.assertLess(split["diagnostics"]["frequency_split_hz"], split["diagnostics"]["record_resolution_hz"])

    def test_early_eof_rejects_partially_decodable_file(self):
        name = "pendulum_L60cm_truncated.mp4"
        if name not in self.rows:
            self.skipTest("Для частично декодируемого MP4 требуется ffmpeg")
        result = self.result(name)
        self.assertEqual(result["status"], "error")
        self.assertIn(f"из {self.reference['pendulum_clean.mp4']['frames']} кадров", result["reason"])
        self.assertFalse(result["quantities"])

    def test_collision_axis_and_identity(self):
        clean = self.result("collision_clean.mp4")["quantities"]
        loss = self.result("collision_resolved_loss.mp4")
        self.assertEqual(loss["status"], "ok", loss["reason"])
        delta = loss["quantities"]["momentum_change_kg_m_s"]
        reference = self.reference["collision_degraded_loss.mp4"]["quantities"]["momentum_change_kg_m_s"]
        self.assertLessEqual(abs(delta["value"] - reference["value"]), reference["abs_tol"])
        self.assertLess(delta["value"], -3 * delta["standard_uncertainty"])
        self.assertEqual(loss["diagnostics"]["momentum_comparison"]["status"], "resolved_departure")
        near_zero = self.result("collision_near_zero_momentum.mp4")
        self.assertEqual(near_zero["status"], "ok")
        zero_quantities = near_zero["quantities"]
        self.assertLess(abs(zero_quantities["momentum_before_kg_m_s"]["value"]), .001)
        self.assertNotIn("relative_momentum_change", zero_quantities)
        self.assertTrue(near_zero["diagnostics"]["relative_momentum_change_reason"])
        for stem in ("collision_relabel", "collision_reverse_axis"):
            with self.subTest(video=stem):
                result = self.result(f"{stem}.mp4")
                self.assertEqual(result["status"], "ok", result["reason"])
                values = result["quantities"]
                self.assertAlmostEqual(values["restitution"]["value"], clean["restitution"]["value"], places=8)
                for key in ("momentum_before_kg_m_s", "momentum_after_kg_m_s", "momentum_change_kg_m_s"):
                    sign = -1 if stem.endswith("axis") else 1
                    self.assertAlmostEqual(values[key]["value"], sign * clean[key]["value"], places=8)

    def test_projectile_rescaling_keeps_frames_on_window_boundaries(self):
        def read_track(name, result):
            return pd.read_csv(self.outdir / name / result["artifacts"]["track"])

        base_name, name = "projectile_window_reference.mp4", "projectile_rescaled_bounds.mp4"
        base, result = self.result(base_name), self.result(name)
        self.assertEqual(result["status"], "ok", result["reason"])
        base_track, track = read_track(base_name, base), read_track(name, result)
        self.assertEqual(list(base_track.frame), list(range(6, 54)))
        self.assertEqual(list(track.frame), list(base_track.frame))
        ratio = 75 / 60
        np.testing.assert_allclose(track.t * ratio, base_track.t, rtol=0, atol=1e-14)
        for key, factor in (("g_m_s2", ratio**2), ("launch_speed_m_s", ratio), ("launch_angle_deg", 1)):
            self.assertAlmostEqual(result["quantities"][key]["value"],
                                   base["quantities"][key]["value"] * factor, places=8, msg=key)

    def test_scale_and_fps_sensitivity_and_budget(self):
        scale, fps = 1.125, .5
        for model, original, laws in (
            ("projectile", "projectile_clean_right", {"g_m_s2": scale * fps**2,
             "launch_speed_m_s": scale * fps, "launch_angle_deg": 1}),
            ("stokes", "stokes_clean", {"terminal_speed_m_s": scale * fps,
             "viscosity_pa_s": 1 / (scale * fps), "reynolds": (scale * fps)**2}),
            ("collision", "collision_clean", {"velocity1_before_m_s": scale * fps,
             "momentum_before_kg_m_s": scale * fps, "restitution": 1, "relative_momentum_change": 1}),
            ("coupled", "coupled_clean", {"frequency_in_hz": fps, "frequency_anti_hz": fps,
             "beat_period_s": 1 / fps, "coupling": 1}),
        ):
            with self.subTest(model=model):
                clean = self.result(f"{original}.mp4")["quantities"]
                result = self.result(f"{model}_scaled.mp4")
                self.assertEqual(result["status"], "ok", result["reason"])
                for key, ratio in laws.items():
                    value = result["quantities"][key]["value"]
                    self.assertAlmostEqual(value / clean[key]["value"], ratio, places=8, msg=key)
        projectile = self.result("projectile_scaled.mp4")["quantities"]
        g = projectile["g_m_s2"]
        self.assertIsNone(g["standard_uncertainty"])
        self.assertGreater(g["known_uncertainty"], 0)
        self.assertIsNone(g["uncertainty_components"]["ruler_clicks"])
        self.assertAlmostEqual(g["uncertainty_components"]["fps"], abs(g["value"]) * .02)
        self.assertAlmostEqual(g["uncertainty_components"]["ruler_length"], abs(g["value"]) * .002 / (1.2 * scale))
        angle = projectile["launch_angle_deg"]["uncertainty_components"]
        self.assertEqual({key: angle[key] for key in ("fps", "ruler_length", "ruler_clicks")},
                         {"fps": 0, "ruler_length": 0, "ruler_clicks": 0})
        stokes = self.result("stokes_scaled.mp4")["quantities"]
        self.assertGreater(stokes["viscosity_pa_s"]["standard_uncertainty"], 0)
        reynolds = stokes["reynolds"]
        self.assertAlmostEqual(reynolds["uncertainty_components"]["fps"], .02 * reynolds["value"])
        self.assertEqual(reynolds["uncertainty_components"]["diameter"], 0)
