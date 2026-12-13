"""Приёмка новых карточек Streamlit с реальной загрузкой синтетических MP4."""
from math import cos, pi, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from src.didactic import Store
from tests.didactic_reference import BALL_COLOR, RULER, _encode, fall_record


APP = str(Path(__file__).resolve().parents[1] / "app.py")
SURFACES = ("Плитка", "Дерево")
MASS_LIMIT = .55
TRAVEL_LIMIT = .45
SPRING_MASS = .030


def _spring_clip(period, index, *, cycles=12):
    """Координата из независимой модели колебаний с заданным полным периодом."""
    fps = 30

    def frames():
        for frame in range(round((cycles * period + .15) * fps)):
            y = round(135 + 28 * cos(2 * pi * frame / (fps * period)))
            image = np.full((270, 240, 3), 43, dtype=np.uint8)
            cv2.circle(image, (95 + index, y), 10, BALL_COLOR, -1, cv2.LINE_AA)
            yield image

    return _encode(frames(), fps=fps, size=(240, 270))


class Stage10StreamlitTest(TestCase):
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
        return next(element for element in getattr(self.app, kind) if element.label.startswith(label))

    def enter(self, kind, label, value):
        self.widget(kind, label).set_value(value)

    def numbers(self, values):
        for label, value in values.items():
            self.enter("number_input", label, value)

    def click(self, label):
        self.widget("button", label).click()
        self.run_app()

    def start(self, task):
        self.app.button(key=f"open-{task}").click()
        self.run_app()
        self.enter("text_input", "Псевдоним", "Тест учебного интерфейса")
        if task.startswith("D05"):
            self.numbers({"Предельная полная подвешенная масса": MASS_LIMIT,
                          "Предельное полное удлинение": TRAVEL_LIMIT,
                          "Масса пружины, кг": SPRING_MASS,
                          "Стандартная неопределённость массы пружины": .0002})
            self.enter("text_area", "Как проверен безопасный", "Пределы синтетического теста зафиксированы заранее.")
        self.numbers({"Коэффициент охвата": 2.0})
        self.enter("text_input", "Как выбран интервал", "Коэффициент для синтетической проверки правила.")
        if task == "D02.3":
            self.numbers({"Допустимое отклонение высоты от цели": .03, "Безопасная предельная высота сброса": .85})
            self.enter("text_area", "Как проверена безопасная высота", "Предел синтетической установки .85 м.")
        if task == "D05":
            self.numbers({"Допустимое отклонение отношения периодов": .04})
        self.click("Создать попытку")
        self.attempt_id = self.app.query_params["attempt"]

    def model(self):
        self.enter("text_area", "Физический закон", "Выбрана физическая модель исходя из условий опыта.")
        self.enter("text_area", "Расчёт, допущения", "Сопоставляю расчёт и независимые контрольные повторы.")

    def base_upload(self, name, data, *, setup, control):
        self.app.file_uploader[0].set_value((name, data, "video/mp4"))
        self.enter("selectbox", "Происхождение файла", "demo")
        self.run_app()
        if control:
            self.widget("checkbox", "Использую этот ролик").check()
        self.enter("selectbox", "Шкала времени", "container")
        self.widget("checkbox", setup).check()
        self.numbers({"Относительная неопределённость частоты": .1, "Дополнительная стандартная неопределённость": .001})
        self.enter("text_input", "Как оценён дополнительный вклад", "Пределы эталона и геометрии заданы генератором.")

    def bounce(self, index, height, restitution, *, control=True, surface=None):
        data = fall_record(index, height=height, restitution=restitution)
        self.base_upload(f"отскок-{index}.mp4", data, setup="Масштаб в плоскости движения", control=control)
        self.widget("checkbox", "Ввести координаты делений вручную").check()
        self.run_app()
        for number, (x, y) in enumerate(RULER["points_px"], start=1):
            self.numbers({f"X точки {number}": x, f"Y точки {number}": y})
        self.numbers({"Длина мерного отрезка": RULER["length_m"], "Стандартная неопределённость длины": .001,
                      "Неопределённость точки": .5})
        if surface:
            self.enter("selectbox", "Покрытие в этой записи", surface)
            self.enter("text_input", "Обозначение мяча", "Мяч А")
        else:
            self.enter("text_input", "Мяч и покрытие", "Мяч А, плитка")
        if control:
            self.numbers({"Фактическая высота отпускания": height,
                          "Стандартная неопределённость замера высоты отпускания": .001})
        self.click("Обработать запись")
        self.assertFalse(self.app.error)

    def spring(self, index, period, mass, *, control=True, fixed_mass=False):
        self.base_upload(f"пружина-{index}.mp4", _spring_clip(period, index),
                         setup="Пружина и крепление те же", control=control)
        if fixed_mass:
            self.enter("selectbox", "Полная подвешенная масса", mass)
        else:
            self.numbers({"Полная подвешенная масса": mass})
        self.numbers({"Наибольшее полное удлинение": .30, "Стандартная неопределённость подвешенной массы": .0002})
        self.enter("text_input", "Пружина и крепление", "Пружина А")
        self.click("Обработать запись")
        self.assertFalse(self.app.error)

    def state(self):
        return Store(self.database).get(self.attempt_id)

    def conclude(self):
        self.assertIn("Самопроверка", [heading.value for heading in self.app.subheader])
        self.enter("text_area", "Что могло повлиять", "Сопоставил расчёт, данные, условия и пригодность.")
        self.enter("text_area", "Вывод и следующая проверка", "Вывод по синтетической серии сохранён.")
        self.click("Сохранить вывод")
        self.assertTrue(self.state()["reflection"])

    def test_surface_loss_six_separate_trials(self):
        self.start("D02.2")
        self.assertFalse(self.app.file_uploader)
        self.model()
        self.enter("text_area", "Покрытия для сравнения", "\n".join(SURFACES))
        self.numbers({"Общая высота сброса": .76, "Допустимое отклонение высоты сброса": .02,
                      "Минимальная полезная разница": 5.0})
        self.click("Зафиксировать исходное решение")
        clip = fall_record(0, height=.76, restitution=.72)
        self.app.file_uploader[0].set_value(("контроль.mp4", clip, "video/mp4")).run()
        self.enter("selectbox", "Шкала времени", "override")
        self.run_app()
        self.click("Обработать запись")
        messages = [error.value for error in self.app.error]
        self.assertTrue(any(all(text in message for text in ("контрольного опыта", "мерного отрезка",
                                                              "частоту съёмки", "Выберите покрытие"))
                            for message in messages))
        self.enter("selectbox", "Шкала времени", "container")
        self.run_app()
        self.assertTrue(any("мерного отрезка" in error.value for error in self.app.error))
        self.assertFalse(any("Укажите фактическую частоту съёмки" in error.value for error in self.app.error))
        self.assertFalse(self.state()["records"])
        for index in range(6):
            self.bounce(index, .76, .72 if index < 3 else .54, surface=SURFACES[index // 3])
            if index == 0:
                self.assertTrue(any("Плитка — 1 из 3 · Дерево — 0 из 3" in warning.value
                                    for warning in self.app.warning))
        state = self.state()
        self.assertEqual(state["frozen"]["surfaces"], list(SURFACES))
        self.assertEqual([record["facts"]["surface"] for record in state["records"]], [SURFACES[0]] * 3 + [SURFACES[1]] * 3)
        self.assertTrue(all("first_bounce_height_m" in record["result"]["quantities"] for record in state["records"]))
        self.assertIn("Сравнение покрытий", [heading.value for heading in self.app.subheader])
        self.conclude()

    def test_bounce_target_keeps_five_preliminary_pairs_and_three_control_trials(self):
        self.start("D02.3")
        self.assertNotIn("Контрольные записи", [heading.value for heading in self.app.subheader])
        for index, height in enumerate((.68, .71, .74, .77, .79)):
            self.bounce(index, height, .74, control=False)
        self.model()
        drop_height = .40 / .74**2
        self.numbers({"Расчётное перемещение до первого касания": .90,
                      "Допустимое отклонение высоты сброса": .025})
        self.click("Зафиксировать исходное решение")
        self.assertIsNone(self.state()["frozen"])
        self.assertNotIn("Контрольные записи", [heading.value for heading in self.app.subheader])
        self.numbers({"Расчётное перемещение до первого касания": drop_height,
                      "Допустимое отклонение высоты сброса": .025})
        self.click("Зафиксировать исходное решение")
        for index in range(5, 8):
            self.bounce(index, drop_height, .74)
        state = self.state()
        self.assertEqual(len(state["frozen"]["preliminary_ids"]), 5)
        self.assertEqual([record["role"] for record in state["records"]], ["preliminary"] * 5 + ["control"] * 3)
        self.assertTrue(all("first_bounce_height_m" in record["result"]["quantities"] for record in state["records"]))
        self.conclude()

    def test_spring_period_ratio_blocks_unsafe_mass_then_verifies_three_trials(self):
        self.start("D05")
        self.assertNotIn("Контрольные записи", [heading.value for heading in self.app.subheader])
        for index in range(3):
            self.spring(index, .6, .08, control=False)
        self.model()
        self.numbers({"Расчётная полная подвешенная масса": .60, "Допустимое отклонение полной подвешенной массы": .01})
        self.click("Зафиксировать исходное решение")
        self.assertTrue(any("нагрузку" in error.value for error in self.app.error))
        self.assertIsNone(self.state()["frozen"])
        self.numbers({"Расчётная полная подвешенная масса": .35})
        self.click("Зафиксировать исходное решение")
        for index in range(3, 6):
            self.spring(index, 1.2, .35)
        state = self.state()
        self.assertEqual(len(state["frozen"]["preliminary_ids"]), 3)
        self.assertEqual([record["role"] for record in state["records"]], ["preliminary"] * 3 + ["control"] * 3)
        self.assertIn("Сравнение периодов", [heading.value for heading in self.app.subheader])
        self.conclude()

    def test_spring_series_shows_period_square_graph(self):
        self.start("D05.1")
        self.assertFalse(self.app.file_uploader)
        self.model()
        masses = (.06, .10, .14, .18)
        for index, mass in enumerate(masses, start=1):
            position = .020 + 9.81 * mass / 8
            self.numbers({f"Полная масса {index}": mass, f"Координата равновесия {index}": position,
                          f"Координата при снятии нагрузки {index}": position})
        self.numbers({"Стандартная неопределённость координаты": .0005})
        self.enter("text_area", "Ось", "Ось вниз, нагрузка и разгрузка совпали.")
        self.click("Зафиксировать исходное решение")
        for index, mass in enumerate(masses):
            period = 2 * pi * sqrt((mass + SPRING_MASS / 3) / 8)
            for run in range(2):
                self.spring(2 * index + run, period, mass, fixed_mass=True)
        self.assertEqual(len(self.state()["records"]), 8)
        self.assertIn("Зависимость периода от массы", [heading.value for heading in self.app.subheader])
        self.assertEqual(len(self.app.get("vega_lite_chart")), 2)
        self.conclude()

    def test_broken_control_video_does_not_create_height_report(self):
        self.start("D02.2")
        self.model()
        self.enter("text_area", "Покрытия для сравнения", "\n".join(SURFACES))
        self.numbers({"Общая высота сброса": .76, "Допустимое отклонение высоты сброса": .02})
        self.click("Зафиксировать исходное решение")
        self.app.file_uploader[0].set_value(("повреждён.mp4", b"no video content", "video/mp4"))
        self.run_app()
        self.assertTrue(any("Не удалось показать первый кадр" in error.value for error in self.app.error))
        self.assertFalse(self.state()["records"])

    def test_partial_return_series_keeps_control_closed(self):
        self.start("D05.1")
        self.model()
        for index, mass in enumerate((.06, .10, .14, .18), start=1):
            self.numbers({f"Полная масса {index}": mass, f"Координата равновесия {index}": .020 + 9.81 * mass / 8})
        self.numbers({"Координата при снятии нагрузки 1": .09})
        self.enter("text_area", "Ось", "Снята только одна координата при разгрузке.")
        self.click("Зафиксировать исходное решение")
        self.assertTrue(any("координаты при снятии" in error.value for error in self.app.error))
        self.assertIsNone(self.state()["frozen"])
        self.assertFalse(self.app.file_uploader)
