"""Автоматические измерения по видео с независимым эталоном."""
from math import floor, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import cv2
import numpy as np

from src.experiments import analyze_experiment
from src.result import result_payload
from tests.didactic_reference import RULER as LOW_BOUNCE_RULER, fall_record

RELEASE = .173
FALL = .40
G = 9.81
HEIGHT = G * FALL**2 / 2
RESTITUTION = .66
RULER = {"points_px": [[40, 35], [40, 435]], "length_m": 1,
         "length_unc_m": .001, "click_unc_px": .5}


def _record(path, fps, *, bounce=False, start=0, end=2, omitted=lambda t: False,
            obscured_release=False, guided_release=False, repositioned=False):
    """Записать координаты из кусочного кинематического расчёта."""
    release = RELEASE + (.60 if repositioned else 0)
    first = release + FALL
    bounds = [first]
    if bounce:
        for i in range(1, 4):
            bounds.append(bounds[-1] + 2 * FALL * RESTITUTION**i)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (272, 464))
    if not writer.isOpened():
        raise OSError("Не удалось создать видеоэталон.")
    try:
        for index in range(floor(start * fps), floor(end * fps)):
            t = index / fps
            height = HEIGHT - G * max(0, t - release)**2 / 2 if t < first else 0
            if repositioned and t < .40:
                # Сначала мяч подносят сверху, затем удерживают на высоте
                # опыта. Это подготовительное движение, до первого сброса.
                moved = min(1.0, max(0.0, (t - .12) / .28))
                height += .22 * (1 - moved)
            if guided_release and release < t < release + .11:
                # Рука ведёт мяч в начале пути. На момент отпускания
                # координата и скорость совпадают с поздней параболой.
                tau = (t - release) / .11
                height = HEIGHT - G * .11**2 * tau**6 * (5 - 4 * tau) / 2
            for left, right in zip(bounds, bounds[1:]):
                if left <= t < right:
                    height = G * (t - left) * (right - t) / 2
                    break
            frame = np.full((464, 272, 3), 45, np.uint8)
            if not omitted(t):
                center_y = round(424 - 400 * height)
                cv2.circle(frame, (136, center_y), 12, (35, 229, 182), -1)
                if obscured_release and t < release + .10:
                    frame[center_y - 13:center_y + 14, 122:136] = 45
            writer.write(frame)
    finally:
        writer.release()


class FlightEventVideoTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.video = Path(temp.name) / "trial.mp4"

    def result(self, model, **options):
        _, summary = analyze_experiment(self.video, model, **options)
        return result_payload(self.video, model, "synthetic", summary, {})

    def test_duration_without_spatial_scale(self):
        for fps in (30, 60, 120):
            with self.subTest(fps=fps):
                _record(self.video, fps)
                result = self.result("fall", fps_rel_unc=.001)
                self.assertEqual(result["status"], "ok", result["diagnostics"])
                events = result["diagnostics"]["fall_events"]
                self.assertEqual(events["contact_type"], "settling")
                self.assertAlmostEqual(events["release_s"], RELEASE, delta=1 / fps)
                self.assertAlmostEqual(events["first_contact_s"], RELEASE + FALL, delta=1 / fps)
                q = result["quantities"]["fall_duration_s"]
                self.assertEqual(q["unit"], "s")
                self.assertAlmostEqual(q["value"], FALL, delta=1 / fps)
                self.assertGreater(q["standard_uncertainty"], 0)
                self.assertIsNone(result["calibration"])

    def test_time_scale_and_missing_uncertainty(self):
        _record(self.video, 60, bounce=True)
        original = self.result("fall")["quantities"]["fall_duration_s"]
        interpreted = self.result("fall", fps=30)["quantities"]["fall_duration_s"]
        self.assertAlmostEqual(2 * original["value"], interpreted["value"], delta=.002)
        self.assertIsNone(original["standard_uncertainty"])
        self.assertIsNone(original["uncertainty_components"]["fps"])
        self.assertAlmostEqual(original["value"], FALL, delta=1 / 60)

    def test_first_bounce_heights_refer_to_same_contact_level(self):
        _record(self.video, 60, bounce=True)
        result = self.result("bounce", ruler=RULER)
        self.assertEqual(result["diagnostics"]["first_bounce"]["status"], "ok", result)
        self.assertIn("restitution_height", result["quantities"])
        height = result["quantities"]["drop_height_m"]
        first = result["quantities"]["first_bounce_height_m"]
        self.assertAlmostEqual(height["value"], HEIGHT, delta=.012)
        self.assertAlmostEqual(first["value"], HEIGHT * RESTITUTION**2, delta=.012)
        self.assertGreater(first["uncertainty_components"]["contact_selection"], 0)
        stretch = self.result("bounce", ruler=dict(RULER, length_m=1.1))
        self.assertAlmostEqual(stretch["quantities"]["first_bounce_height_m"]["value"], 1.1 * first["value"])
        no_scale = self.result("bounce")
        self.assertEqual(no_scale["diagnostics"]["first_bounce"]["status"], "needs_measurement")

    def test_reference_from_turns_has_incomplete_height_uncertainty(self):
        _record(self.video, 60, bounce=True, end=1.30)
        result = self.result("bounce", ruler=RULER)
        self.assertEqual(result["diagnostics"]["first_bounce"]["contact_reference"],
                         "both_trajectory_turns")
        for key in ("drop_height_m", "first_bounce_height_m"):
            q = result["quantities"][key]
            self.assertIsNone(q["standard_uncertainty"])
            self.assertIsNone(q["uncertainty_components"]["contact_deformation"])
            self.assertGreater(q["known_uncertainty"], 0)

    def test_rejects_missing_release_or_contact(self):
        for options in ({"start": .19}, {"end": .50}, {"omitted": lambda t: .54 < t < .60}):
            with self.subTest(case=options):
                _record(self.video, 60, **options)
                result = self.result("fall")
                self.assertNotIn("fall_duration_s", result["quantities"])
                self.assertEqual(result["diagnostics"]["fall_events"]["status"], "unusable")

    def test_rejects_obscured_or_guided_release_with_clean_late_parabola(self):
        for defect, reason in (("obscured_release", "контур мяча"),
                               ("guided_release", "Ранние кадры")):
            with self.subTest(defect=defect):
                _record(self.video, 60, **{defect: True})
                result = self.result("fall")
                self.assertNotIn("fall_duration_s", result["quantities"])
                self.assertEqual(result["status"], "unusable")
                self.assertIn(reason, result["reason"])
                self.assertEqual(result["diagnostics"]["fall_events"]["status"], "unusable")

    def test_local_hold_after_repositioning(self):
        _record(self.video, 120, repositioned=True)
        result = self.result("fall", fps_rel_unc=.001)
        events = result["diagnostics"]["fall_events"]
        self.assertEqual(events["status"], "ok", events)
        self.assertEqual(events["release_window"], "local_hold")
        self.assertGreater(events["initial_fit"]["rms_px"], events["initial_fit"]["rms_limit_px"])
        self.assertAlmostEqual(events["release_s"], .60 + RELEASE, delta=1 / 120)
        self.assertAlmostEqual(result["quantities"]["fall_duration_s"]["value"], FALL, delta=1 / 120)

    def test_local_hold_still_rejects_occluded_release(self):
        _record(self.video, 120, repositioned=True, obscured_release=True)
        result = self.result("fall")
        events = result["diagnostics"]["fall_events"]
        self.assertEqual(events["status"], "unusable", events)
        self.assertNotIn("fall_duration_s", result["quantities"])
        self.assertEqual(events["reason_code"], "release_contour")
        self.assertEqual(events["evidence"]["release_window"], "local_hold")
        self.assertGreater(events["evidence"]["radius_deviation_px"], events["evidence"]["radius_limit_px"])

    def test_rejects_incomplete_or_skipped_first_bounce(self):
        # Вторая вершина может оставаться видимой после пропуска первой.
        for options in ({"end": .88}, {"omitted": lambda t: .70 < t < 1.0}):
            with self.subTest(case=options):
                _record(self.video, 60, bounce=True, **options)
                result = self.result("bounce", ruler=RULER)
                self.assertIn("fall_duration_s", result["quantities"])
                self.assertNotIn("first_bounce_height_m", result["quantities"])
                self.assertEqual(result["diagnostics"]["first_bounce"]["status"], "unusable")

    def test_run_with_small_second_rebound_and_visible_rest_level(self):
        height, restitution, fps = .74, .42, 120
        self.video.write_bytes(fall_record(3, height=height, restitution=restitution, fps=fps))
        result = self.result("bounce", ruler=LOW_BOUNCE_RULER)
        rebound = result["diagnostics"]["first_bounce"]
        second_contact = .249 + sqrt(2 * height / 9.81) * (1 + 2 * restitution)
        self.assertEqual(rebound["status"], "ok", rebound)
        self.assertEqual(rebound["second_contact_selection"], "resting_center_low_rebound")
        self.assertAlmostEqual(rebound["second_contact_s"], second_contact, delta=1 / fps)
        self.assertAlmostEqual(result["quantities"]["first_bounce_height_m"]["value"],
                               height * restitution**2, delta=.004)

    def test_small_second_rebound_cannot_hide_missing_first_apex(self):
        self.video.write_bytes(fall_record(3, height=.74, restitution=.42, fps=120, hide_apex=True))
        result = self.result("bounce", ruler=LOW_BOUNCE_RULER)
        self.assertNotIn("first_bounce_height_m", result["quantities"])
        self.assertEqual(result["diagnostics"]["first_bounce"]["reason_code"], "bounce_gap")
