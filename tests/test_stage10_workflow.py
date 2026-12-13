"""Независимые эталоны для учебных подзадач и проверка структуры архива Pixel 7."""
from copy import deepcopy
import csv
import json
from math import cos, pi, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from src.didactic import Store, check
from src.didactic_tasks import TASKS, attempt_task
from tests.didactic_reference import RULER, _encode, fall_record


COVERAGE = {"coverage_factor": 2.0, "coverage_basis": "Фиксированная полуширина для условного теста."}
SPRING = dict(COVERAGE, spring_mass_kg=.03, spring_mass_unc_kg=.0001,
              safe_mass_kg=.50, safe_travel_m=.65, safety_basis="Условные рабочие пределы тестового стенда.")
BASE = {"model": "Выведено из физической модели", "calculation": "Расчёт и проверка условий до контроля."}
FACTS = {"timing_verified": True, "setup_verified": True, "condition": "Стенд 1",
         "extra_uncertainty": .0004, "uncertainty_basis": "Проверка условного бюджета по эталону."}
K = 8.0


def spring_video(mass, index, *, stiffness=K, cycles=11):
    """Равномерная пружина в приближении малых колебаний и полностью видимая метка."""
    period = 2 * pi * sqrt((mass + SPRING["spring_mass_kg"] / 3) / stiffness)
    fps = 30

    def frames():
        for i in range(round(1.0 + fps * (cycles * period + .15))):
            displacement = .043 * cos(2 * pi * i / fps / period)
            center_y = round(115 + index + 350 * displacement)
            frame = np.full((220, 256, 3), 44, np.uint8)
            cv2.circle(frame, (120 + index, center_y), 11, (35, 229, 182), -1, cv2.LINE_AA)
            yield frame

    return period, _encode(frames(), fps=fps, size=(256, 220))


class Stage10WorkflowTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Store(Path(directory.name) / "attempts.sqlite3")

    def bounce(self, attempt, index, height, e, *, role="control", facts=None, fps_unc=.0005, hide_apex=False):
        facts = {**FACTS, **(facts or {})}
        options = {"ruler": RULER, "fps_rel_unc": fps_unc}
        video = fall_record(index, height=height, restitution=e, fps=120, hide_apex=hide_apex)
        return self.store.add_video(attempt, role, f"bounce-{index}.mp4", video, "synthetic", options, facts)

    def spring(self, attempt, index, mass, *, role="control", fps_unc=.001, facts=None, cycles=11):
        expected, video = spring_video(mass, index, cycles=cycles)
        options = {"mass_kg": mass, "mass_unc_kg": .0001, "fps_rel_unc": fps_unc}
        facts = {**FACTS, "max_extension_m": .1 + 9.81 * mass / K, **(facts or {})}
        record = self.store.add_video(attempt, role, f"spring-{index}.mp4", video, "synthetic", options, facts)
        return expected, record

    def test_surface_loss_independent_series_and_common_scale(self):
        attempt = self.store.create("D02.2", "Покрытия", COVERAGE)
        with patch("src.didactic.process_video", side_effect=AssertionError("Анализ начался до фиксации")):
            with self.assertRaises(ValueError):
                self.bounce(attempt, 0, .74, .65, facts={"surface": "Плитка"})
        plan = dict(BASE, surfaces=["Плитка", "Коврик"], drop_height_m=.74, condition_delta_m=.025,
                    min_loss_difference=.08)
        frozen = self.store.freeze(attempt, plan)
        with self.assertRaises(ValueError):
            self.store.freeze(attempt, dict(plan, min_loss_difference=.1))
        with self.assertRaises(ValueError):
            self.bounce(attempt, 0, .74, .65, facts={"surface": "Незапланированное"})
        expected = {"Плитка": 1 - .65**2, "Коврик": 1 - .42**2}
        for index in range(6):
            surface, e = ("Плитка", .65) if index % 2 == 0 else ("Коврик", .42)
            output = self.bounce(attempt, index, .74, e, facts={"surface": surface})
            observed = output["result"]["quantities"]
            self.assertIn("first_bounce_height_m", observed, output["result"]["diagnostics"])
            self.assertAlmostEqual(observed["first_bounce_height_m"]["value"], .74 * e**2, delta=.01)
            if index == 3:
                details = output["result"]["diagnostics"]["first_bounce"]
                self.assertEqual(details["second_contact_selection"], "resting_center_low_rebound")
                exact_contact = .24 + index * .003 + (1 + 2 * e) * sqrt(2 * .74 / 9.81)
                self.assertAlmostEqual(details["second_contact_s"], exact_contact, delta=1 / 120)
        state = self.store.get(attempt)
        checked = check(state)
        rows = checked["details"]["series_rows"]
        self.assertEqual([row["repeat_count"] for row in rows], [3, 3])
        for row in rows:
            self.assertAlmostEqual(row["mean_loss_fraction"], expected[row["surface"]], delta=.01)
        comparison = checked["details"]["comparisons"][0]
        self.assertEqual(comparison["state"], "outside")
        self.assertLess(comparison["difference"], -.20)
        edge = deepcopy(state)
        diff, width = abs(comparison["difference"]), comparison["expanded_uncertainty"]
        edge["frozen"]["min_loss_difference"] = diff - width
        self.assertEqual(check(edge)["details"]["comparisons"][0]["state"], "border")
        edge["frozen"]["min_loss_difference"] = diff + width
        self.assertEqual(check(edge)["details"]["comparisons"][0]["state"], "inside")
        self.assertEqual(state["frozen"], frozen)
        self.assertEqual([event["kind"] for event in state["events"][:2]], ["created", "frozen"])
        self.assertTrue(all(record["at"] > frozen["at"] for record in state["records"]))

        altered = deepcopy(state)
        for record in altered["records"]:
            for quantity in record["result"]["quantities"].values():
                values = quantity["uncertainty_components"]
                if "ruler_length" in values:
                    values["ruler_length"] *= 2
                    quantity["standard_uncertainty"] = sqrt(sum(value**2 for value in values.values()))
        # Вклад линейки меняет проверку общей абсолютной высоты, но сокращается в самой доле.
        reference = [row["loss_standard_uncertainty"] for row in checked["details"]["measurements"]]
        self.assertEqual([row["loss_standard_uncertainty"] for row in check(altered)["details"]["measurements"]],
                         reference)
        independent = deepcopy(state)
        independent["records"][-1]["facts"].update(drop_height_m=.741, drop_height_unc_m=.0005)
        self.assertIn("comparisons", check(independent)["details"])
        # 0,762 м проходит общий диапазон 0,74±0,025 м, но противоречит видео.
        independent["records"][-1]["facts"]["drop_height_m"] = .762
        conflict = check(independent)["details"]
        self.assertNotIn("comparisons", conflict)
        self.assertTrue(any("Независимый замер и видеовысота сброса расходятся" in issue
                            for issue in conflict["records"][-1]["issues"]))
        incomplete = deepcopy(state)
        incomplete["records"][-1]["facts"]["extra_uncertainty"] = None
        self.assertNotIn("comparisons", check(incomplete)["details"])

    def test_bounce_target_preliminary_then_three_controls(self):
        cfg = dict(COVERAGE, height_tolerance_m=.025, safe_drop_height_m=1.0,
                   safety_basis="Высота условного стенда ограничена одним метром.")
        attempt = self.store.create("D02.3", "Отскок 40 см", cfg)
        target, e = .40, .80
        height = target / e**2
        plan = dict(BASE, value=height, condition_delta_m=.020)
        with self.assertRaises(ValueError):
            self.store.freeze(attempt, plan)
        for index, preliminary in enumerate((.58, .60, .625, .65, .67)):
            self.bounce(attempt, index, preliminary, e, role="preliminary")
        with self.assertRaises(ValueError):
            self.store.freeze(attempt, dict(plan, value=1.1))
        frozen = self.store.freeze(attempt, plan)
        self.assertEqual(len(frozen["preliminary_ids"]), 5)
        for index in (5, 6, 7):
            q = self.bounce(attempt, index, height, e,
                            facts={"drop_height_m": height, "drop_height_unc_m": .001})["result"]["quantities"]
            self.assertAlmostEqual(q["first_bounce_height_m"]["value"], target, delta=.01)
        state = self.store.get(attempt)
        self.assertEqual(check(state)["details"]["within_tolerance"], {"inside": 3, "outside": 0, "border": 0})
        self.assertEqual([record["role"] for record in state["records"]], ["preliminary"] * 5 + ["control"] * 3)
        missed = deepcopy(state)
        missed["records"][-1]["result"]["quantities"].pop("first_bounce_height_m")
        self.assertNotIn("within_tolerance", check(missed)["details"])
        wrong_height = deepcopy(state)
        wrong_height["records"][-1]["facts"]["drop_height_m"] = .70
        self.assertNotIn("within_tolerance", check(wrong_height)["details"])
        missing_height = deepcopy(state)
        missing_height["frozen"]["condition_delta_m"] = 10.0
        missing_height["records"][-1]["facts"]["drop_height_m"] = None
        self.assertNotIn("within_tolerance", check(missing_height)["details"])
        unsafe = dict(FACTS, drop_height_m=.999, drop_height_unc_m=.002)
        with patch("src.didactic.process_video", side_effect=AssertionError("Небезопасный дубль обработан")):
            with self.assertRaises(ValueError):
                self.store.add_video(attempt, "control", "unsafe.mp4", b"video", "synthetic", {}, unsafe)
        exact = deepcopy(state)
        for record, value in zip(exact["records"][-3:], (.415, .435, .436)):
            quantity = record["result"]["quantities"]["first_bounce_height_m"]
            values = quantity["uncertainty_components"]
            quantity["uncertainty_components"] = dict.fromkeys(values, 0.0) | {"tracking": .005}
            quantity.update(value=value, standard_uncertainty=.005)
            record["facts"]["extra_uncertainty"] = 0.0
        self.assertEqual(check(exact)["details"]["within_tolerance"], {"inside": 1, "outside": 1, "border": 1})
        self.store.reflect(attempt, "Три независимых контроля.", "Сопоставил исходный расчёт с измерениями.")
        retry = self.store.retry(attempt)
        self.assertEqual(len(self.store.get(retry)["records"]), 5)
        self.assertIsNone(self.store.get(retry)["frozen"])
        self.assertEqual(self.store.get(attempt)["frozen"], frozen)

    def test_spring_period_ratio_uses_spring_mass_and_keeps_uncertain_common_fps(self):
        settings = dict(SPRING, period_factor=2.0, ratio_tolerance=.03)
        attempt = self.store.create("D05", "Отношение периодов", settings)
        start_mass = .100
        planned_mass = 4 * (start_mass + .03 / 3) - .03 / 3
        answer = dict(BASE, value=planned_mass, mass_tolerance_kg=.005)
        with self.assertRaises(ValueError):
            self.store.freeze(attempt, answer)
        _, short = self.spring(attempt, 8, start_mass, role="preliminary", cycles=5)
        self.assertIn("period_s", short["result"]["quantities"])
        self.assertLess(short["result"]["diagnostics"]["cycles_observed"], 10)
        for index in range(3):
            expected, record = self.spring(attempt, index, start_mass, role="preliminary")
            self.assertAlmostEqual(record["result"]["quantities"]["period_s"]["value"], expected, delta=.003)
            if index == 1:
                with self.assertRaises(ValueError):
                    self.store.freeze(attempt, answer)
        with self.assertRaises(ValueError):
            self.store.freeze(attempt, dict(answer, value=.51))
        frozen = self.store.freeze(attempt, answer)
        self.assertAlmostEqual(frozen["baseline_mass_kg"], start_mass)
        for index in (3, 4, 5):
            expected, record = self.spring(attempt, index, planned_mass)
            self.assertAlmostEqual(record["result"]["quantities"]["period_s"]["value"], expected, delta=.003)
            self.assertEqual(record["options"]["spring_mass_kg"], .03)
        state = self.store.get(attempt)
        details = check(state)["details"]
        self.assertAlmostEqual(details["predicted_period_ratio"], 2.0)
        self.assertAlmostEqual(details["period_ratio"], 2.0, delta=.004)
        self.assertEqual(details["ratio_interval_state"], "inside")
        # Для неизвестной связи между шкалами двух фаз вклад FPS оставлен в верхней оценке.
        self.assertGreaterEqual(details["ratio_expanded_uncertainty"], COVERAGE["coverage_factor"] * 2 * .001 * 1.99)
        incomplete = deepcopy(state)
        incomplete["records"][-1]["result"]["quantities"]["period_s"]["uncertainty_components"]["fps"] = None
        incomplete["records"][-1]["result"]["quantities"]["period_s"]["standard_uncertainty"] = None
        self.assertNotIn("ratio_interval_state", check(incomplete)["details"])
        unsafe = dict(FACTS, max_extension_m=.66)
        with patch("src.didactic.process_video", side_effect=AssertionError("Небезопасный дубль обработан")):
            with self.assertRaises(ValueError):
                self.store.add_video(attempt, "control", "unsafe.mp4", b"video", "synthetic",
                                     {"mass_kg": planned_mass, "mass_unc_kg": .0001}, unsafe)
            with self.assertRaises(ValueError):
                self.store.add_video(attempt, "control", "unsafe-mass.mp4", b"video2", "synthetic",
                                     {"mass_kg": .499, "mass_unc_kg": .002}, dict(FACTS, max_extension_m=.3))

    def test_spring_static_and_dynamic_series_and_missing_repeat(self):
        attempt = self.store.create("D05.1", "Линеаризация", SPRING)
        masses = [.06, .10, .14, .18]
        positions = [.08 + 9.81 * mass / K for mass in masses]
        answer = dict(BASE, masses_kg=masses, static_readings_m=positions, static_return_m=positions,
                      static_position_unc_m=.0005, static_basis="Условная независимая статическая шкала.",
                      dependence="shared")
        self.store.freeze(attempt, answer)
        with self.assertRaises(ValueError):
            self.spring(attempt, 0, .16)
        for index, mass in enumerate(masses):
            for repeat in range(2):
                period, record = self.spring(attempt, 2 * index + repeat, mass, cycles=10)
                self.assertAlmostEqual(record["result"]["quantities"]["period_s"]["value"], period, delta=.003)
        state = self.store.get(attempt)
        details = check(state)["details"]
        self.assertEqual([row["repeat_count"] for row in details["series_rows"]], [2] * 4)
        self.assertAlmostEqual(details["slope"], 4 * pi**2 / K, delta=.02)
        self.assertAlmostEqual(details["dynamic_stiffness"], K, delta=.05)
        self.assertAlmostEqual(details["static_stiffness"], K)
        self.assertAlmostEqual(details["effective_spring_mass"], .03 / 3, delta=.001)
        self.assertTrue(all(abs(row["residual_s2"]) < .003 for row in details["series_rows"]))
        self.assertIn("stiffness_difference_uncertainty_bound", details)
        hysteresis = deepcopy(state)
        hysteresis["frozen"]["static_return_m"][1] += .005
        comparison = check(hysteresis)
        self.assertIn("Обратимость статического ряда пока не подтверждена", comparison["agreement"])
        self.assertNotIn("stiffness_difference_uncertainty_bound", comparison["details"])
        removed = deepcopy(state)
        removed["records"].pop()
        self.assertNotIn("dynamic_stiffness", check(removed)["details"])

    def test_previous_prediction_revision_is_reopenable(self):
        attempt = self.store.create("D02", "Старая редакция")
        state = self.store.get(attempt)
        task = attempt_task(state)
        self.assertEqual((task.id, task.revision, task.criterion_revision), ("D02", 1, 1))
        self.assertEqual(task.rule, "prediction_interval")
        self.assertEqual(TASKS["D02"].public_id, "D02.1")
        self.assertEqual(Store(self.store.path).get(attempt)["settings"], state["settings"])


class Pixel7AuditContractTest(TestCase):
    def test_both_pipelines_account_for_all_36_historical_intervals(self):
        root = Path(__file__).resolve().parents[1]
        with (root / "docs/shooting/pixel7_robustness.csv").open(encoding="utf-8") as file:
            audit = list(csv.DictReader(file))
        with (root / "data/videos/26,11,26/intervals.csv").open(encoding="utf-8") as file:
            ids = {row["id"] for row in csv.DictReader(file)}
        self.assertEqual(len(ids), 36)
        self.assertEqual(len(audit), 72)
        for pipeline in ("all-drops", "all-drops-s75"):
            rows = [row for row in audit if row["track_set"] == pipeline]
            self.assertEqual({row["id"] for row in rows}, ids)
            self.assertEqual(len(rows), len(ids))
            self.assertTrue(any(row["pts_minus_uniform_duration_ms"] for row in rows))
            for row in rows:
                self.assertEqual(row["height_has_full_budget"], "False")
                with self.subTest(id=row["id"], pipeline=pipeline):
                    if row["fall_status"] == "ok":
                        self.assertTrue(row["duration_s"])
                    else:
                        self.assertTrue(row["fall_reason_code"])
                        self.assertTrue(row["fall_reason"])
                        self.assertIsInstance(json.loads(row["fall_evidence"]), dict)
