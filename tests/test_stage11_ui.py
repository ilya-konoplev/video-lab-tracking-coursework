"""Проверка Streamlit с загрузкой исходных синтетических MP4 в обычные формы."""

from math import atan, asin, cos, degrees, hypot, radians, sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.didactic import Store, check
from src.didactic_adjustment_ui import SETUP_LABELS
from src.didactic_tasks import ADJUSTMENT_SETTINGS
from tests.test_stage11_observations import RELEASE_S, collision_clip, motion_clip, stokes_clip


APP = str(Path(__file__).resolve().parents[1] / "app.py")


class Stage11StreamlitTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = Path(directory.name) / "attempts.sqlite3"
        environment = patch.dict("os.environ", {"LAB_TRACKING_DB": str(self.database)})
        environment.start()
        self.addCleanup(environment.stop)
        self.app = AppTest.from_file(APP, default_timeout=45)
        self.run_app()

    def run_app(self):
        self.app.run()
        self.assertFalse(self.app.exception)

    def widget(self, kind, label):
        fields = [element for element in getattr(self.app, kind) if element.label.startswith(label)]
        self.assertEqual(len(fields), 1, (label, [element.label for element in getattr(self.app, kind)]))
        return fields[0]

    def enter(self, kind, label, value):
        self.widget(kind, label).set_value(value)

    def numbers(self, entries):
        for label, value in entries.items():
            self.enter("number_input", label, value)

    def click(self, label):
        self.widget("button", label).click()
        self.run_app()

    def start(self, task_id):
        self.app.button(key=f"open-{task_id}").click()
        self.run_app()
        self.enter("text_input", "Псевдоним", "Независимый тест Streamlit")
        self.click("Создать попытку")
        self.attempt = self.app.query_params["attempt"]
        self.assertTrue(self.attempt)

    def state(self):
        return Store(self.database).get(self.attempt)

    def upload(self, task_id, index, clip, setting, *, control):
        data, options = clip[:2]
        self.assertEqual(len(self.app.file_uploader), 1)
        self.app.file_uploader[0].set_value((f"опыт-{index}.mp4", data, "video/mp4"))
        self.enter("selectbox", "Происхождение файла", "demo")
        self.run_app()
        if control:
            self.widget("checkbox", "Использую этот ролик").check()
        self.enter("selectbox", "Шкала времени", "container")
        self.widget("checkbox", SETUP_LABELS[task_id]).check()
        self.enter("text_input", "Обозначение установки", "Один синтетический стенд")
        self.numbers({ADJUSTMENT_SETTINGS[task_id]: setting})
        self.widget("checkbox", "Ввести координаты делений вручную").check()
        self.run_app()
        ruler = options["ruler"]
        for index, (x, y) in enumerate(ruler["points_px"], start=1):
            self.numbers({f"X точки {index}": round(x), f"Y точки {index}": round(y)})
        self.numbers({"Длина мерного отрезка": ruler["length_m"]})
        if task_id == "D07":
            if control:
                self.widget("checkbox", "Посмотреть соседние кадры").check()
                self.run_app()
                self.numbers({"Номер кадра для просмотра": 20})
                self.run_app()
                previews = [caption for image in self.app.image for caption in image.captions
                            if caption.startswith("Кадр ")]
                self.assertEqual([caption.split()[1] for caption in previews], ["19", "20", "21"])
                self.numbers({"Время отпускания": RELEASE_S})
            else:
                self.numbers({"Начало участка движения": .65, "Конец участка движения": 1.58})
        elif task_id == "D09":
            self.numbers({"Начало участка до удара": options["before_s"][0],
                          "Конец участка до удара": options["before_s"][1],
                          "Начало участка после удара": options["after_s"][0],
                          "Конец участка после удара": options["after_s"][1],
                          "Масса первого шара": options["mass1_kg"], "Масса второго шара": options["mass2_kg"]})
        elif task_id == "D10":
            self.enter("selectbox", "Цвет отслеживаемого объекта", "small_dark")
            self.numbers({"Температура жидкости": 22.6, "Начало участка движения": .10,
                          "Конец участка движения": 2., "Плотность материала шарика": options["sphere_density_kg_m3"],
                          "Плотность жидкости": options["fluid_density_kg_m3"],
                          "Минимальный внутренний размер сосуда": options["vessel_width_m"]})
        self.click("Обработать запись")
        self.assertFalse(self.app.error, [error.value for error in self.app.error])
        return self.state()["records"][-1]

    def freeze(self, task_id, setting):
        self.enter("text_area", "Физический закон", "Расчёт выполнен по предварительному анализу.")
        self.enter("text_area", "Расчёт, допущения", "Сохранён исходный расчёт и условия проверки новой настройки.")
        self.numbers({f"Расчётная настройка · {ADJUSTMENT_SETTINGS[task_id]}": setting})
        self.click("Зафиксировать исходное решение")
        self.assertFalse(self.app.error, [error.value for error in self.app.error])
        self.assertTrue(self.state()["frozen"])

    def test_catalog_and_D07_frame_crossing_workflow(self):
        available = {item.key for item in self.app.button if item.key and item.key.startswith("open-D")}
        self.assertEqual(available, {"open-D01", "open-D02", "open-D02.2", "open-D02.3", "open-D04",
                                     "open-D05", "open-D05.1", "open-D06", "open-D07", "open-D08",
                                     "open-D09", "open-D10"})
        self.start("D07")
        self.assertNotIn("Контрольные записи", [heading.value for heading in self.app.subheader])
        preliminary = self.upload("D07", 0, motion_clip("incline", kind="accelerated", acceleration=.85),
                                  20., control=False)
        self.assertIn("mu", preliminary["result"]["quantities"])
        angle = radians(20.)
        mu = (9.81 * sin(angle) - .85) / (9.81 * cos(angle))
        setting = degrees(atan(mu) + asin(1. / (9.81 * hypot(1., mu))))
        self.freeze("D07", setting)
        control = self.upload("D07", 1, motion_clip("incline"), setting, control=True)
        self.assertAlmostEqual(control["result"]["quantities"]["time_to_distance_s"]["value"], 1., delta=.035)
        self.assertIn("Самопроверка", [heading.value for heading in self.app.subheader])
        self.assertTrue(check(self.state())["details"]["measurements"])

    def test_D09_pilot_goal_does_not_prevent_preliminary_upload(self):
        self.app.button(key="open-D09").click()
        self.run_app()
        self.assertFalse(any("допуск к цели" in widget.label or "отклонение от целевой скорости" in widget.label
                             for widget in self.app.number_input))
        self.app.query_params.clear()
        self.run_app()
        self.start("D09")
        self.assertIsNone(self.widget("number_input", "Пробная целевая скорость").value)
        self.assertNotIn("Контрольные записи", [heading.value for heading in self.app.subheader])
        for index, incoming in enumerate((.70, .95)):
            height = 7 * incoming**2 / (10 * 9.81)
            report = self.upload("D09", index, collision_clip(incoming=incoming), height, control=False)
            self.assertAlmostEqual(report["result"]["quantities"]["restitution"]["value"], .73, delta=.025)
        speed = .61
        self.numbers({"Пробная целевая скорость": speed, "Допустимое отклонение от целевой скорости": .03})
        self.enter("text_input", "Основание пробной цели", "Пробная цель для независимого синтетического опыта.")
        self.click("Записать пробную цель")
        self.assertEqual(self.state()["settings"]["pilot_target"], speed)
        self.assertEqual(self.state()["settings"]["pilot_tolerance"], .03)
        incoming = speed * (.17 + .22) / (.17 * (1 + .73))
        height = 7 * incoming**2 / (10 * 9.81)
        self.freeze("D09", height)
        control = self.upload("D09", 2, collision_clip(incoming=incoming), height, control=True)
        self.assertAlmostEqual(control["result"]["quantities"]["velocity2_after_m_s"]["value"], speed, delta=.010)
        self.assertIn("Самопроверка", [heading.value for heading in self.app.subheader])

    def test_D10_small_dark_ball_at_original_resolution(self):
        self.start("D10")
        preliminary = stokes_clip(small_dark=True)
        record = self.upload("D10", 0, preliminary, .0022, control=False)
        media = record["result"]["diagnostics"]["media"]
        self.assertEqual(media["original_frame_size"], [800, 760])
        self.assertFalse(media["media_resized"])
        self.assertAlmostEqual(record["result"]["quantities"]["terminal_speed_m_s"]["value"], .008,
                               delta=.00025)
        self.assertIn("reynolds", record["result"]["quantities"])
        diameter = .0024
        target = .008 * (diameter / .0022)**2
        self.numbers({"Пробная целевая скорость": target})
        self.enter("text_input", "Основание пробной цели", "Проверка на синтетическом падении.")
        self.click("Записать пробную цель")
        self.freeze("D10", diameter)
        clip = stokes_clip(diameter=diameter, speed=target, small_dark=True, index=3)
        control = self.upload("D10", 1, clip, diameter, control=True)
        self.assertEqual(control["result"]["status"], "ok", control["result"]["reason"])
        self.assertAlmostEqual(control["result"]["quantities"]["terminal_speed_m_s"]["value"], target,
                               delta=.00025)
        self.assertIn("Самопроверка", [heading.value for heading in self.app.subheader])

    def test_D06_and_D08_forms_expose_different_preliminary_inputs(self):
        for task_id, expected_fields in (("D06", ("Время отпускания", ADJUSTMENT_SETTINGS["D06"])),
                                         ("D08", ("Полная масса поднимаемого груза", ADJUSTMENT_SETTINGS["D08"],
                                                  "Начало участка движения"))):
            with self.subTest(task_id=task_id):
                self.app.query_params.clear()
                self.run_app()
                self.start(task_id)
                self.assertEqual(len(self.app.file_uploader), 1)
                self.assertNotIn("Контрольные записи", [heading.value for heading in self.app.subheader])
                for field in expected_fields:
                    self.assertIsNotNone(self.widget("number_input", field))
