"""Проверка протокола D06–D10 через загрузку MP4 и SQLite."""

from math import atan, asin, cos, degrees, hypot, radians, sin, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.didactic import Store, check
from src.didactic_tasks import TASKS
from tests.test_stage11_observations import RELEASE, collision_clip, coupled_clip, motion_clip, stokes_clip


G = 9.81
FACTS = {"condition": "Стенд независимой синтетики", "setup_verified": True,
         "timing_verified": True, "extra_uncertainty": .001,
         "uncertainty_basis": "Разрешение опорной геометрии эталона."}


def plan(value, calculation):
    return {"value": value, "model": "Рабочая модель установки с указанными допущениями.",
            "calculation": calculation}


class Stage11WorkflowTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Store(Path(directory.name) / "attempts.sqlite3")

    def record(self, attempt, role, clip, setting, *, index=0, extra_facts=None):
        video, options = clip[:2]
        facts = dict(FACTS, setting_value=setting) | (extra_facts or {})
        return self.store.add_video(attempt, role, f"опыт-{index}.mp4", video,
                                    "synthetic", options, facts)

    def assert_observed(self, record, key, value, delta):
        report = record["result"]
        self.assertIn(key, report["quantities"], (report["reason"], report["diagnostics"]))
        self.assertAlmostEqual(report["quantities"][key]["value"], value, delta=delta)
        self.assertTrue(record["track"])
        self.assertTrue(record["plot"])

    def assert_control_after_preliminary(self, attempt, preliminary, control):
        state = self.store.get(attempt)
        self.assertEqual(state["frozen"]["preliminary_ids"], [record["id"] for record in preliminary])
        self.assertTrue(all(record["at"] <= state["frozen"]["at"] < control["at"]
                            for record in preliminary))
        self.assertEqual([record["role"] for record in state["records"]],
                         ["preliminary"] * len(preliminary) + ["control"])
        outcome = check(state)
        self.assertTrue(outcome["details"]["measurements"], outcome)
        return state, outcome

    def test_D06_workflow_and_repeat_protect_evidence(self):
        attempt = self.store.create("D06", "Связанные маятники")
        preliminary_clip = coupled_clip(maximum_s=8.), {"observation": RELEASE, "fps_rel_unc": .0005}
        next_attachment = .15 * sqrt(8. / 10.)
        answer = plan(next_attachment, "0,15 м × √(8 с / 10 с)")
        with self.assertRaises(ValueError):
            self.store.freeze(attempt, answer)
        with patch("src.didactic.process_video", side_effect=AssertionError("Допуск к анализу до расчёта")):
            with self.assertRaises(ValueError):
                self.record(attempt, "control", preliminary_clip, .15)
        preliminary = self.record(attempt, "preliminary", preliminary_clip, .15)
        self.assert_observed(preliminary, "envelope_peak_time_s", 8., .55)
        self.store.freeze(attempt, answer)
        with self.assertRaises(ValueError):
            self.store.freeze(attempt, dict(answer, value=.20))
        with self.assertRaises(ValueError):
            self.record(attempt, "control", preliminary_clip, next_attachment)
        control_clip = coupled_clip(index=2), preliminary_clip[1]
        control = self.record(attempt, "control", control_clip, next_attachment, index=1)
        self.assert_observed(control, "envelope_peak_time_s", 10., .55)
        original, _ = self.assert_control_after_preliminary(attempt, [preliminary], control)
        self.store.reflect(attempt, "Время определено по огибающей.", "Повторю с другой настройкой.")
        retry = self.store.retry(attempt)
        retry_state = self.store.get(retry)
        self.assertEqual([record["id"] for record in retry_state["records"]], [preliminary["id"]])
        self.assertIsNone(retry_state["frozen"])
        self.assertEqual(self.store.get(attempt)["frozen"], original["frozen"])
        self.store.freeze(retry, answer)
        with self.assertRaises(ValueError):
            self.record(retry, "control", control_clip, next_attachment)

    def test_D07_uses_friction_previously_and_measured_crossing_in_control(self):
        attempt = self.store.create("D07", "Наклонная плоскость")
        video, options = motion_clip("incline", kind="accelerated", acceleration=.85)
        options.update(start_s=.65, end_s=1.58)
        preliminary = self.record(attempt, "preliminary", (video, options), 20.)
        angle = radians(20.)
        mu = (G * sin(angle) - .85) / (G * cos(angle))
        self.assert_observed(preliminary, "mu", mu, .006)
        calculated = degrees(atan(mu) + asin(1. / (G * hypot(1., mu))))
        self.store.freeze(attempt, plan(calculated, "Из μ при 20° и требуемого a=1 м/с²."))
        video, options = motion_clip("incline")
        options.update(observation=RELEASE, angle_deg=calculated)
        control = self.record(attempt, "control", (video, options), calculated, index=1)
        self.assert_observed(control, "time_to_distance_s", 1., .035)
        self.assert_control_after_preliminary(attempt, [preliminary], control)

    def test_D08_needs_distinct_preliminary_masses_and_rise_from_frames(self):
        attempt = self.store.create("D08", "Машина Атвуда")
        preliminary = []
        calculated = .500 * (G + .2) / (G - .2)
        answer = plan(calculated, "Подбор из a=0,20 м/с² с оценкой инерции и трения на предварительных опытах.")
        for index, counterweight in enumerate((.525, .536)):
            acceleration = G * (counterweight - .500) / (counterweight + .500)
            video, options = motion_clip("atwood", kind="accelerated", acceleration=acceleration,
                                         remaining=-.70, index=index)
            options.update(start_s=.66, end_s=1.7, mass2_kg=counterweight)
            record = self.record(attempt, "preliminary", (video, options), counterweight, index=index)
            self.assert_observed(record, "acceleration_m_s2", -acceleration, .020)
            preliminary.append(record)
            if index == 0:
                with self.assertRaises(ValueError):
                    self.store.freeze(attempt, answer)
        self.store.freeze(attempt, answer)
        video, options = motion_clip("atwood")
        options.update(observation=RELEASE, mass2_kg=calculated)
        control = self.record(attempt, "control", (video, options), calculated, index=2)
        self.assert_observed(control, "time_to_distance_s", 2., .035)
        self.assert_control_after_preliminary(attempt, preliminary, control)

    def test_D09_pilot_target_selected_after_preliminary_and_measured_after_impact(self):
        attempt = self.store.create("D09", "Столкновение")
        preliminary = []
        for index, incoming in enumerate((.70, .95)):
            clip = collision_clip(incoming=incoming)
            height = 7 * incoming**2 / (10 * G)
            record = self.record(attempt, "preliminary", clip, height, index=index)
            self.assert_observed(record, "velocity1_before_m_s", incoming, .010)
            self.assert_observed(record, "restitution", .73, .025)
            preliminary.append(record)
        pilot_speed = .61
        incoming = pilot_speed * (.17 + .22) / (.17 * (1 + .73))
        height = 7 * incoming**2 / (10 * G)
        answer = plan(height, "Линейная калибровка v₁²(h) по двум разгонам и e по столкновениям.")
        self.assertIsNone(TASKS["D09"].target)
        with self.assertRaises(ValueError):
            self.store.freeze(attempt, answer)
        self.store.set_pilot_target(attempt, pilot_speed, "Пробная скорость задана независимой синтетикой.")
        self.store.freeze(attempt, answer)
        with self.assertRaises(ValueError):
            self.store.set_pilot_target(attempt, .71, "Попытка изменить цель после расчёта.")
        control = self.record(attempt, "control", collision_clip(incoming=incoming, axis_sign=-1), height, index=4)
        self.assert_observed(control, "velocity2_after_m_s", -pilot_speed, .010)
        _, outcome = self.assert_control_after_preliminary(attempt, preliminary, control)
        self.assertAlmostEqual(outcome["details"]["measurements"][0]["observation"], pilot_speed, delta=.010)

    def test_D09_rejects_late_velocity_and_moving_second_ball(self):
        cfg = {"pilot_target": .61, "pilot_target_basis": "Цель для независимой проверки."}
        attempt = self.store.create("D09", "Столкновение", cfg)
        height = .06
        for index, incoming in enumerate((.70, .95)):
            self.record(attempt, "preliminary", collision_clip(incoming=incoming), .05 + .02 * index, index=index)
        self.store.freeze(attempt, plan(height, "Сопоставление скоростей в окнах у контакта."))
        late = collision_clip(incoming=.90, delayed_window=True)
        moving = collision_clip(incoming=.90, second_before=.08)
        cases = (late, moving)
        for index, clip in enumerate(cases, start=3):
            control = self.record(attempt, "control", clip, height, index=index)
            self.assertEqual(control["result"]["status"], "ok", control["result"]["reason"])
            self.assert_observed(control, "velocity2_after_m_s", clip[2], .010)
            if clip is late:
                # Истинная скорость сразу после контакта на 0,30 м/с ниже поздней оценки.
                near_contact_velocity = late[2] - .30
                self.assertGreater(control["result"]["quantities"]["velocity2_after_m_s"]["value"],
                                   near_contact_velocity + .25)
        outcome = check(self.store.get(attempt))
        self.assertFalse(outcome["details"]["measurements"], outcome)
        self.assertTrue(all(item["issues"] for item in outcome["details"]["records"]))

    def test_D10_pilot_target_uses_fixed_material_and_publishes_Re(self):
        attempt = self.store.create("D10", "Стокс")
        facts = {"temperature_c": 22.6}
        preliminary = self.record(attempt, "preliminary", stokes_clip(), .0022, extra_facts=facts)
        self.assert_observed(preliminary, "terminal_speed_m_s", .008, .0001)
        diameter = .0024
        speed = .008 * (diameter / .0022)**2
        self.assertIsNone(TASKS["D10"].target)
        self.store.set_pilot_target(attempt, speed, "Пробная скорость из независимого генератора.")
        answer = plan(diameter, "d₁ × √(vц/v₁) при сохранённых материале, жидкости и температуре.")
        self.store.freeze(attempt, answer)
        clip = stokes_clip(speed=speed, diameter=diameter, index=2)
        control = self.record(attempt, "control", clip, diameter, index=1, extra_facts=facts)
        self.assert_observed(control, "terminal_speed_m_s", speed, .0001)
        expected_re = 18 * 1260 * speed**2 / (1230 * G * diameter)
        self.assert_observed(control, "reynolds", expected_re, .002)
        self.assert_control_after_preliminary(attempt, [preliminary], control)
        narrow = stokes_clip(speed=speed, diameter=diameter, width=.08, index=4)
        rejected = self.record(attempt, "control", narrow, diameter, index=2, extra_facts=facts)
        self.assert_observed(rejected, "terminal_speed_m_s", speed, .0001)
        self.assertEqual(rejected["result"]["status"], "unusable")
        outcome = check(self.store.get(attempt))
        self.assertEqual(len(outcome["details"]["measurements"]), 2)
        self.assertTrue(any("Стокса" in issue for issue in outcome["details"]["records"][-1]["issues"]))
