"""Сквозные учебные сценарии поверх фактического декодирования и SQLite."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch

from src.didactic import TASKS, Store, check, preview_video
from src.didactic_tasks import TASK_VERSIONS
from tests.didactic_reference import FALL_DURATION, FALL_HEIGHT, G, RULER, fall_record, pendulum_record


SETUP = {"timing_verified": True, "setup_verified": True, "new_trial": True,
         "provenance": "demo", "condition": "Проверка-1", "extra_uncertainty": .001,
         "uncertainty_basis": "Геометрия задана генератором, точность контрольного нуля ограничена."}
COVERAGE = {"coverage_factor": 2, "coverage_basis": "Условный коэффициент охвата для проверки правила."}
FPS = {"fps_rel_unc": .001}


class TeachingFlowTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "attempts.sqlite3"
        self.store = Store(self.path)

    def upload(self, attempt, data, *, role="control", options=FPS, facts=SETUP, name="run.mp4"):
        return self.store.add_video(attempt, role, name, data, "synthetic", options, facts)

    def test_d01_freeze_repeats_reopen_and_retry(self):
        attempt = self.store.create("D01", "D01 проверка", COVERAGE)
        data = fall_record()
        preview = preview_video("run.mp4", data)
        self.assertEqual(preview.shape[:2], (406, 320))
        with patch("src.didactic.process_video", side_effect=AssertionError("Утечка до фиксации")):
            with self.assertRaises(ValueError):
                self.upload(attempt, data)
        with self.assertRaises(ValueError):
            self.store.hint(attempt, 2)
        self.assertTrue(self.store.hint(attempt, 1))
        self.assertTrue(self.store.hint(attempt, 2))
        answer = {"value": FALL_HEIGHT, "model": "Равноускоренное движение из покоя",
                  "calculation": "h = gt²/2; три сброса с рассчитанной высоты."}
        frozen = self.store.freeze(attempt, answer)
        self.assertEqual(frozen, self.store.freeze(attempt, answer))
        with self.assertRaises(ValueError):
            Store(self.path).freeze(attempt, dict(answer, value=.5))
        first = self.upload(attempt, data, name="первый.mp4")
        duplicate = self.upload(attempt, data, name="другое имя.mp4")
        self.assertEqual(first["id"], duplicate["id"])
        self.assertEqual(first["result"]["schema_version"], 1)
        self.assertEqual(first["result"]["source"], "synthetic")
        self.assertIsNotNone(first["plot"])
        self.assertTrue(first["track"].startswith(b"frame,"))
        for index in (1, 2):
            self.upload(attempt, fall_record(index))
        resumed = Store(self.path).get(attempt)
        self.assertEqual(len(resumed["records"]), 3)
        self.assertTrue(all(record["role"] == "control" for record in resumed["records"]))
        for record in resumed["records"]:
            q = record["result"]["quantities"]["fall_duration_s"]
            self.assertEqual(q["unit"], "s")
            self.assertAlmostEqual(q["value"], FALL_DURATION, delta=1 / 60)
            self.assertGreater(q["standard_uncertainty"], 0)
        assessed = check(resumed)
        self.assertNotEqual(assessed["agreement"], assessed["goal"])
        self.assertIn("допуск", assessed["goal"].lower())
        self.store.reflect(attempt, "Сравнил все три записи и границы событий.", "Сохранён исходный расчёт.")
        repeats = Store(self.path).retry(attempt)
        self.assertEqual(Store(self.path).get(repeats)["parent_id"], attempt)
        self.assertIsNone(self.store.get(repeats)["frozen"])
        self.assertFalse(self.store.get(repeats)["records"])
        self.store.freeze(repeats, answer)
        with self.assertRaises(ValueError):
            self.upload(repeats, data)
        self.assertEqual(self.store.get(attempt)["frozen"], frozen)
        self.assertEqual(len(self.store.get(attempt)["records"]), 3)
        self.store.delete(attempt)
        for not_found in (attempt, repeats):
            with self.assertRaises(ValueError):
                self.store.get(not_found)

    def test_d02_preliminary_visible_control_closed_and_coverage(self):
        attempt = self.store.create("D02", "D02 проверка")
        e = .7
        control_height = .76
        expected = control_height * e**2
        answer = {"value": expected, "model": "Оцениваю отношение высот",
                  "calculation": "Умножаю высоту на среднее отношение, разброс оцениваю по отдельным сбросам.",
                  "drop_height_m": control_height, "low": expected - .035, "high": expected + .035,
                  "max_half_width": .050, "basis": "Условный предиктивный интервал по контрольному примеру.",
                  "prediction_kind": "true", "dependence": "independent",
                  "condition_delta_m": .012, "coverage_factor": 2.0}
        options = dict(FPS, ruler=RULER)
        with self.assertRaises(ValueError):
            self.store.freeze(attempt, answer)
        with self.assertRaises(ValueError):
            self.upload(attempt, b"not a video", options=options)
        preliminary_data = []
        for index, height in enumerate((.70, .71, .72, .71, .70)):
            data = fall_record(index, height=height, restitution=e)
            record = self.upload(attempt, data, role="preliminary", options=options)
            self.assertEqual(record["role"], "preliminary")
            self.assertAlmostEqual(record["result"]["quantities"]["first_bounce_height_m"]["value"],
                                   height * e**2, delta=.015)
            self.assertAlmostEqual(record["result"]["quantities"]["drop_height_m"]["value"], height, delta=.015)
            preliminary_data.append(data)
        self.assertEqual(len(self.store.get(attempt)["records"]), 5)
        frozen = self.store.freeze(attempt, answer)
        self.assertEqual(len(frozen["preliminary_ids"]), 5)
        self.assertAlmostEqual(frozen["value"], expected)
        with self.assertRaises(ValueError):
            self.upload(attempt, preliminary_data[0], options=options)
        bad = fall_record(7, height=control_height, restitution=e, hide_apex=True)
        measured = dict(SETUP, drop_height_m=control_height, drop_height_unc_m=.001)
        no_apex = self.upload(attempt, bad, options=options, facts=measured)
        self.assertNotIn("first_bounce_height_m", no_apex["result"]["quantities"])
        good = self.upload(attempt, fall_record(8, height=control_height, restitution=e),
                           options=options, facts=measured)
        self.assertAlmostEqual(good["result"]["quantities"]["first_bounce_height_m"]["value"], expected, delta=.015)
        self.assertTrue(check(self.store.get(attempt))["agreement"])
        self.store.reflect(attempt, "Сверил первый отскок и раздельные серии.", "Контроль интерпретирован.")
        repeat = self.store.retry(attempt)
        self.assertEqual({record["role"] for record in self.store.get(repeat)["records"]}, {"preliminary"})
        self.assertEqual(len(self.store.get(repeat)["records"]), 5)
        self.assertTrue(all(record["inherited"] for record in self.store.get(repeat)["records"]))
        self.assertIsNone(self.store.get(repeat)["frozen"])
        self.assertEqual(len(self.store.get(attempt)["records"]), 7)

    def test_d04_verified_period_can_be_available_without_length(self):
        attempt = self.store.create("D04", "D04 проверка", COVERAGE)
        design = {"value": G / pi**2, "model": "Нитяной маятник в приближении малых углов",
                  "calculation": "l = g(T/2π)²; время десяти циклов отдельно по секундомеру."}
        time_measurement = {"elapsed_s": 20.02, "cycles": 10, "independent": True, "uncertainty": .004,
                            "video_extra_uncertainty": .002, "basis": "Условная независимая оценка периода."}
        data = pendulum_record(2.0)
        with self.assertRaises(ValueError):
            self.store.verify(attempt, time_measurement)
        self.store.freeze(attempt, design)
        with self.assertRaises(ValueError):
            self.upload(attempt, data, facts=dict(SETUP, angle_deg=4.3))
        self.assertAlmostEqual(self.store.verify(attempt, time_measurement)["value"], 2.002)
        with self.assertRaises(ValueError):
            self.store.verify(attempt, dict(time_measurement, elapsed_s=19.9))
        # Годная серия и три степени пригодности — период доступен, g без длины отсутствует.
        for index, period in enumerate((2.000, 2.002, 2.004)):
            record = self.upload(attempt, data if not index else pendulum_record(period, index),
                                 facts=dict(SETUP, angle_deg=4.3))
            self.assertEqual(record["result"]["status"], "needs_measurement")
            self.assertNotIn("g_m_s2", record["result"]["quantities"])
            self.assertAlmostEqual(record["result"]["quantities"]["period_s"]["value"], period, delta=.002)
            self.assertGreaterEqual(record["result"]["diagnostics"]["cycles_observed"], 10)
        state = self.store.get(attempt)
        assessed = check(state)
        self.assertNotEqual(assessed["goal"], assessed["reasoning"])
        # Удаляем существенный вклад во всех отчётах: итог должен измениться.
        incomplete = deepcopy(state)
        for record in incomplete["records"]:
            quantity = record["result"]["quantities"]["period_s"]
            quantity["standard_uncertainty"] = None
            quantity["uncertainty_components"]["fps"] = None
        self.assertNotEqual(check(incomplete)["goal"], assessed["goal"])
        self.store.reflect(attempt, "Сверил видео и секундомер.", "Вывод по проверке сохранён.")
        self.assertIsNone(self.store.get(self.store.retry(attempt))["verification"])

    def test_error_record_and_incomplete_budget_preserved(self):
        attempt = self.store.create("D01", "Ошибки")
        self.store.freeze(attempt, {"value": FALL_HEIGHT, "model": "Свободное падение",
                                   "calculation": "Выбрал высоту из зависимости от времени."})
        for name, data in (("bad.txt", b"not a video"), ("empty.mp4", b"")):
            with self.assertRaises(ValueError):
                self.upload(attempt, data, name=name)
        broken = self.upload(attempt, b"not a video", name="bad.mp4")
        self.assertEqual(broken["result"]["status"], "error")
        self.assertTrue(broken["result"]["reason"])
        self.assertIsNone(broken["plot"])
        data = fall_record()
        incomplete = self.upload(attempt, data, options={})
        self.assertIsNone(incomplete["result"]["quantities"]["fall_duration_s"]["standard_uncertainty"])
        revised = self.upload(attempt, data)
        self.assertNotEqual(revised["id"], incomplete["id"])
        self.assertEqual(len(self.store.get(attempt)["records"]), 3)
        self.assertIsNone(self.store.get(attempt)["records"][1]["result"]["quantities"]
                          ["fall_duration_s"]["standard_uncertainty"])

    def test_concurrent_freeze_claims_one_snapshot(self):
        attempt = self.store.create("D01", "Две вкладки")
        barrier = Barrier(2)

        def submit(height):
            store = Store(self.path)
            barrier.wait(timeout=10)
            try:
                return store.freeze(attempt, {"value": height, "model": "Свободное падение",
                                               "calculation": "Проект из закона движения."})["value"]
            except ValueError:
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(submit, (.7848, .82)))
        self.assertEqual(outcomes.count(None), 1)
        resumed = Store(self.path).get(attempt)
        self.assertEqual(resumed["frozen"]["value"], next(value for value in outcomes if value is not None))
        self.assertEqual(sum(event["kind"] == "frozen" for event in resumed["events"]), 1)

    def test_concurrent_upload_publishes_one_result(self):
        attempt = self.store.create("D01", "Параллельная загрузка")
        self.store.freeze(attempt, {"value": FALL_HEIGHT, "model": "Свободное падение",
                                   "calculation": "Высота рассчитана до контрольной серии."})
        barrier = Barrier(2)
        report = {"schema_version": 1, "model": "fall", "source": "synthetic", "status": "ok"}

        def finish_processing(*args):
            barrier.wait(timeout=10)
            return report, b"plot", b"track"

        def upload():
            return self.upload(attempt, b"same experimental recording")

        with patch("src.didactic.process_video", side_effect=finish_processing):
            with ThreadPoolExecutor(max_workers=2) as pool:
                first, second = [job.result(timeout=15) for job in (pool.submit(upload), pool.submit(upload))]
        self.assertEqual(first["id"], second["id"])
        state = self.store.get(attempt)
        self.assertEqual(len(state["records"]), 1)
        self.assertEqual(sum(event["kind"] == "recorded" for event in state["events"]), 1)

    def test_sibling_attempts_cannot_reuse_a_control_record(self):
        first = self.store.create("D01", "Повторная серия")
        answer = {"value": FALL_HEIGHT, "model": "Падение из покоя",
                  "calculation": "Расчёт высоты до съёмки."}
        self.store.freeze(first, answer)
        self.upload(first, fall_record())
        self.store.reflect(first, "Определяю длительность по записи.", "Нужна повторная проверка.")
        left, right = self.store.retry(first), self.store.retry(first)
        for attempt in (left, right):
            self.store.freeze(attempt, answer)
        original = fall_record(1)
        published = self.upload(left, original)
        with patch("src.didactic.process_video", side_effect=AssertionError("Дубль попал в анализатор")):
            with self.assertRaises(ValueError):
                self.upload(right, original, name="другое-имя.mp4")
        amended = self.upload(left, original, options={"fps_rel_unc": .002})
        self.assertNotEqual(published["id"], amended["id"])
        self.assertEqual(len(self.store.get(left)["records"]), 2)
        self.assertEqual(amended["digest"], published["digest"])
        self.assertFalse(self.store.get(right)["records"])
        self.assertEqual(self.upload(right, fall_record(2))["role"], "control")

    def test_catalog_active_versions(self):
        self.assertEqual({task.id for task in TASKS.values() if task.available},
                         {"D01", "D02", "D02.2", "D02.3", "D04", "D05", "D05.1",
                          "D06", "D07", "D08", "D09", "D10"})
        self.assertEqual(TASKS["D02"].public_id, "D02.1")
        self.assertEqual(len(TASKS), 13)
        for task in TASKS.values():
            if not task.available:
                with self.assertRaises(ValueError):
                    self.store.create(task.id, "Не согласована")

    def test_new_task_can_reuse_a_model_without_changing_existing_attempts(self):
        baseline = TASKS["D01"]
        added = replace(baseline, id="TEST-FALL", revision=1, title="Проверка подключения профиля",
                        min_control=1)
        key = (added.id, added.revision, added.criterion_revision)
        before = self.store.create(baseline.id, "Исходная задача")
        with patch.dict(TASKS, {added.id: added}), patch.dict(TASK_VERSIONS, {key: added}):
            attempt = self.store.create(added.id, "Другой учебный сценарий", COVERAGE)
            self.store.freeze(attempt, {"value": FALL_HEIGHT, "model": "Падение из покоя",
                                       "calculation": "Подключён отдельный вариант на прежней модели."})
            state = self.store.get(attempt)
            self.assertEqual(state["task_revision"], 1)
            self.assertEqual(self.store.get(before)["task_revision"], baseline.revision)
            record = self.upload(attempt, fall_record())
            self.assertEqual(record["result"]["model"], "fall")
            self.assertAlmostEqual(record["result"]["quantities"]["fall_duration_s"]["value"],
                                   FALL_DURATION, delta=1 / 60)
            self.assertFalse(self.store.get(before)["records"])
