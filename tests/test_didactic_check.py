"""Проверка правил на вручную заданных бюджетах и пограничных примерах."""
from copy import deepcopy
from unittest import TestCase

from src.didactic import TASKS, check


def _attempt(task_id, *, answer=None):
    task = TASKS[task_id]
    return {"id": "test", "task_id": task_id, "task_revision": task.revision,
            "criterion_revision": task.criterion_revision, "settings": {
                "coverage_factor": 2, "coverage_basis": "Коэффициент выбран для граничной проверки."},
            "frozen": {"value": 1.0, **(answer or {})}, "verification": None,
            "reflection": None, "records": []}


def _record(task_id, record_id, value, *, role="control", standard=0, source="synthetic"):
    task = TASKS[task_id]
    measurements = {"bounce": "first_bounce", "fall": "fall_events"}
    diagnostics = {"media": {"container_cfr": True}, "cycles_observed": 12}
    if task.model in measurements:
        diagnostics[measurements[task.model]] = {"status": "ok"}
    quantity = {"unit": task.unit, "value": value,
                "standard_uncertainty": standard, "known_uncertainty": standard,
                "uncertainty_components": {"fit": 0.0, "fps": standard}}
    facts = {"timing_verified": True, "setup_verified": True, "angle_deg": 4.0,
             "extra_uncertainty": 0.0, "uncertainty_basis": "Известные тестовые вклады.",
             "condition": "контрольный стенд", "provenance": "demo", "new_trial": False}
    return {"id": record_id, "name": f"{record_id}.mp4", "digest": record_id, "options": {},
            "role": role, "source": source, "facts": facts,
            "result": {"schema_version": 1, "status": "ok", "model": task.model,
                       "source": source, "quantities": {task.quantity: quantity}, "diagnostics": diagnostics}}


def _periods(center, standard):
    attempt = _attempt("D04")
    attempt["verification"] = {"value": 2.0, "uncertainty": .004, "independent": True,
                               "video_extra_uncertainty": 0.0, "basis": "Независимые часы."}
    attempt["records"] = [_record("D04", f"control-{index}", center, standard=standard) for index in range(3)]
    return attempt


def _prediction(value, *, prediction_kind="true", standard=.005, half_width_limit=.05, height=.76,
                u_height=.001, condition_delta=.012, dependence=None):
    attempt = _attempt("D02", answer={
        "value": .400, "drop_height_m": .760, "condition_delta_m": condition_delta,
        "max_half_width": half_width_limit, "low": .360, "high": .440,
        "coverage_factor": 2, "prediction_kind": prediction_kind,
        "dependence": dependence or ("same_method" if prediction_kind == "observed" else "independent"),
        "preliminary_ids": [f"prelim-{index}" for index in range(5)],
    })
    for name in attempt["frozen"]["preliminary_ids"]:
        trial = _record("D02", name, .385, role="preliminary", standard=standard)
        q = trial["result"]["quantities"]
        q["drop_height_m"] = dict(q["first_bounce_height_m"], value=.730)
        attempt["records"].append(trial)
    control = _record("D02", "control", value, standard=standard)
    control["facts"].update(drop_height_m=height, drop_height_unc_m=u_height)
    attempt["records"].append(control)
    return attempt


class RulesTest(TestCase):
    def test_pendulum_closed_boundary_and_inadequate_resolution(self):
        for center, sigma, wording in (
            (2.020, .010, "целиком внутри"),
            (2.050, .005, "захватывает границу"),
            (2.060, .005, "за пределами"),
            (2.000, .015, "превышает 0,020"),
        ):
            with self.subTest(center=center, standard=sigma):
                result = check(_periods(center, sigma))
                self.assertIn(wording, result["goal"])
                self.assertAlmostEqual(result["details"]["series_expanded_uncertainty"], 2 * sigma)
                self.assertAlmostEqual(result["details"]["series_budget"]["fps_shared"], sigma)
                self.assertIn("синтетика", result["quality"].lower())
                self.assertIn("обоснование", result["reasoning"].lower())
        result = check(_periods(2.020, .010))
        self.assertIn("разность больше", result["agreement"].lower())
        self.assertIn("целиком внутри", result["goal"])

    def test_pendulum_rejects_unverified_time_missing_fit_and_unknown_version(self):
        for change in ("time", "fit", "version", "units"):
            attempt = _periods(2.0, .005)
            report = attempt["records"][0]["result"]
            with self.subTest(change=change):
                if change == "time":
                    report["diagnostics"]["media"]["container_cfr"] = None
                elif change == "fit":
                    del report["quantities"]["period_s"]["uncertainty_components"]["fit"]
                elif change == "version":
                    report["schema_version"] = 2
                else:
                    report["quantities"]["period_s"]["unit"] = "m"
                result = check(attempt)
                self.assertNotIn("целиком внутри", result["goal"])

    def test_prediction_includes_boundaries_and_retains_measurement_budget(self):
        for value, expected in ((.430, "inside"), (.450, "border"), (.451, "outside")):
            with self.subTest(value=value):
                result = check(_prediction(value))
                item = result["details"]["measurements"][-1]
                self.assertEqual(item["interval_state"], expected)
                self.assertAlmostEqual(item["additional_comparison_width"], .010)
        result = check(_prediction(.440, prediction_kind="observed"))
        item = result["details"]["measurements"][-1]
        self.assertEqual(item["interval_state"], "inside")
        self.assertIsNone(item["additional_comparison_width"])
        self.assertAlmostEqual(item["observation_uncertainty"], .005)

    def test_prediction_overwide_or_unknown_dependence_stays_descriptive(self):
        for case in (
            _prediction(.400, half_width_limit=.03),
            _prediction(.400, dependence="unknown"),
            _prediction(.400, height=.775),
            _prediction(.400, standard=None),
        ):
            result = check(case)
            item = result["details"]["measurements"][-1]
            self.assertTrue(item["issues"])
            self.assertNotIn("interval_state", item)

    def test_fall_results_depend_on_explicit_tolerance_and_independent_repeats(self):
        attempt = _attempt("D01")
        attempt["records"] = [_record("D01", str(index), value, standard=.010)
                              for index, value in enumerate((.400, .410, .450))]
        self.assertIn("ещё требуется согласовать", check(attempt)["goal"])
        attempt["settings"]["tolerance_s"] = .025
        result = check(attempt)
        self.assertEqual(result["details"]["within_tolerance"], {"inside": 1, "outside": 1, "border": 1})
        duplicate = deepcopy(attempt["records"][0])
        duplicate["id"] = "Повторная обработка"
        attempt["records"][1] = duplicate
        self.assertNotIn("within_tolerance", check(attempt)["details"])
