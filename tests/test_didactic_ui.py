"""Приёмка русскоязычных форм Streamlit через AppTest и реальную загрузку MP4."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.didactic import Store
from src.didactic_tasks import TASKS, TASK_VERSIONS
from tests.didactic_reference import FALL_HEIGHT, RULER, fall_record, pendulum_record


APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _widget(elements, prefix):
    return next(element for element in elements if element.label.startswith(prefix))


class StreamlitDidacticTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = Path(directory.name) / "attempts.sqlite3"
        environment = patch.dict("os.environ", {"LAB_TRACKING_DB": str(self.database)})
        environment.start()
        self.addCleanup(environment.stop)
        self.app = AppTest.from_file(APP, default_timeout=30).run()
        self.assertFalse(self.app.exception)

    def start(self, task_id):
        self.app.button(key=f"open-{task_id}").click().run()
        _widget(self.app.text_input, "Псевдоним").set_value("Тест интерфейса")
        if task_id == "D04":
            _widget(self.app.number_input, "Коэффициент охвата").set_value(2.0)
            _widget(self.app.text_input, "Как выбран интервал").set_value("Коэффициент условного примера.")
        self.click("Создать попытку")
        self.assertIn("attempt", self.app.query_params)
        self.attempt = self.app.query_params["attempt"]

    def click(self, label):
        _widget(self.app.button, label).click().run()
        self.assertFalse(self.app.exception)

    def model(self, label, value):
        _widget(self.app.text_area, "Физический закон").set_value("Модель для самостоятельной проверки")
        _widget(self.app.text_area, "Расчёт, допущения").set_value("Сопоставление расчёта с независимым опытом.")
        _widget(self.app.number_input, label).set_value(value)

    def upload(self, name, data, *, setup=None, control=True, ruler=False):
        self.app.file_uploader[0].set_value((name, data, "video/mp4")).run()
        self.assertFalse(self.app.exception)
        _widget(self.app.selectbox, "Происхождение файла").set_value("demo").run()
        if control:
            _widget(self.app.checkbox, "Использую этот ролик").check()
        _widget(self.app.selectbox, "Шкала времени").set_value("container")
        _widget(self.app.checkbox, setup).check()
        _widget(self.app.number_input, "Относительная неопределённость частоты").set_value(.1)
        if ruler:
            _widget(self.app.checkbox, "Ввести координаты").check().run()
            for index, (x, y) in enumerate(RULER["points_px"], start=1):
                _widget(self.app.number_input, f"X точки {index}").set_value(x)
                _widget(self.app.number_input, f"Y точки {index}").set_value(y)
            _widget(self.app.number_input, "Длина мерного отрезка").set_value(1.0)
            _widget(self.app.number_input, "Стандартная неопределённость длины").set_value(.001)
            _widget(self.app.number_input, "Неопределённость точки").set_value(.5)
            _widget(self.app.text_input, "Мяч и покрытие").set_value("Мяч А, плитка")
            _widget(self.app.number_input, "Дополнительная стандартная неопределённость").set_value(.001)
            _widget(self.app.text_input, "Как оценён дополнительный вклад").set_value("Эталон задан видеогенератором.")
            if control:
                _widget(self.app.number_input, "Фактическая высота отпускания").set_value(.76)
                _widget(self.app.number_input, "Стандартная неопределённость замера высоты отпускания").set_value(.001)
        self.click("Обработать запись")

    def conclude(self):
        _widget(self.app.text_area, "Что могло повлиять").set_value("Определить пригодность записи и проверить настройку.")
        _widget(self.app.text_area, "Вывод и следующая").set_value("Сохранить данные и объяснить расхождение.")
        self.click("Сохранить вывод")
        self.assertIn("Ваш вывод", [element.value for element in self.app.subheader])

    def test_d01_catalog_to_conclusion_and_retry(self):
        self.assertEqual(len([button for button in self.app.button if button.label == "Открыть задачу"]), 12)
        self.start("D01")
        self.assertFalse(self.app.file_uploader)
        self.model("Расчётное перемещение", FALL_HEIGHT)
        self.click("Зафиксировать исходное решение")
        self.assertEqual(len(self.app.file_uploader), 1)
        _widget(self.app.checkbox, "Контрольная съёмка проведена").check().run()
        _widget(self.app.selectbox, "Происхождение файла").set_value("provided").run()
        blind = _widget(self.app.checkbox, "До фиксации исходного решения")
        self.assertFalse(blind.value)
        for index in range(3):
            self.upload(f"падение-{index}.mp4", fall_record(index), setup="Мяч отпущен из покоя")
        store = Store(self.database)
        self.assertEqual(store.get(self.attempt)["frozen"]["value"], FALL_HEIGHT)
        self.assertEqual(len(store.get(self.attempt)["records"]), 3)
        self.assertIn("Самопроверка", [element.value for element in self.app.subheader])
        self.conclude()
        self.click("Начать повторную попытку")
        child = self.app.query_params["attempt"]
        self.assertEqual(store.get(child)["parent_id"], self.attempt)
        self.assertFalse(self.app.file_uploader)

    def test_d01_incomplete_series_and_recovery(self):
        self.start("D01")
        self.assertIn(self.attempt, [element.proto.code_text for element in self.app.get("code")])
        self.assertTrue(any("Расчёт (сейчас)" in caption.value for caption in self.app.caption))
        self.assertTrue(any("допуск времени" in info.value and "коэффициент охвата" in info.value
                            for info in self.app.info))
        self.app.query_params.clear()
        self.app.run()
        _widget(self.app.text_input, "Код попытки").set_value(self.attempt).run()
        self.click("Открыть попытку")
        self.assertEqual(self.app.query_params["attempt"], self.attempt)
        self.model("Расчётное перемещение", FALL_HEIGHT)
        self.click("Зафиксировать исходное решение")
        self.assertTrue(any("Контрольные записи (сейчас)" in caption.value for caption in self.app.caption))
        self.assertTrue(any("Без проверенной частоты" in warning.value for warning in self.app.warning))
        clip = fall_record()
        self.app.file_uploader[0].set_value(("падение.mp4", clip, "video/mp4")).run()
        _widget(self.app.checkbox, "Контрольная съёмка проведена").check()
        _widget(self.app.checkbox, "Мяч отпущен из покоя").check()
        self.click("Обработать запись")
        self.assertTrue(any("0 из 3" in warning.value for warning in self.app.warning))
        self.assertTrue(any("без подтверждённой шкалы времени — 1" in warning.value for warning in self.app.warning))
        self.assertEqual(_widget(self.app.selectbox, "Цвет мяча").value, "default")
        self.app.file_uploader[0].set_value(("падение.mp4", clip, "video/mp4")).run()
        _widget(self.app.checkbox, "Контрольная съёмка проведена").check()
        _widget(self.app.checkbox, "Мяч отпущен из покоя").check()
        _widget(self.app.selectbox, "Шкала времени").set_value("container")
        self.click("Обработать запись")
        self.assertTrue(any("1 из 3" in warning.value for warning in self.app.warning))
        self.assertTrue(any("Добавьте ещё 2" in warning.value for warning in self.app.warning))
        self.assertTrue(any("По видео падение заняло" in element.value for element in self.app.markdown))
        self.assertFalse(any("без подтверждённой шкалы времени" in warning.value for warning in self.app.warning))
        self.assertFalse(any(button.label == "Сохранить вывод" for button in self.app.button))
        _widget(self.app.text_area, "Что могло повлиять").set_value("Нужны дополнительные дубли.")
        _widget(self.app.text_area, "Вывод и следующая").set_value("Собрать полную серию.")
        self.click("Завершить с неполной серией")
        self.assertFalse(self.app.file_uploader)
        self.assertTrue(Store(self.database).get(self.attempt)["reflection"])

    def test_d02_shows_preliminary_measurements_before_freeze(self):
        self.start("D02")
        self.assertNotIn("Контрольные записи", [element.value for element in self.app.subheader])
        self.assertFalse(any(button.label == "Зафиксировать исходное решение" for button in self.app.button))
        self.assertTrue(any("Форма прогноза откроется" in info.value for info in self.app.info))
        for index, height in enumerate((.71, .72, .71, .70, .71)):
            self.upload(f"предварительный-{index}.mp4", fall_record(index, height=height, restitution=.7),
                        setup="Масштаб в плоскости движения", ruler=True, control=False)
        self.assertTrue(any("5 из необходимых 5" in caption.value for caption in self.app.caption))
        self.model("Прогноз высоты первого", .76 * .49)
        _widget(self.app.number_input, "Запланированная высота").set_value(.76)
        _widget(self.app.number_input, "Допустимое отклонение").set_value(.02)
        _widget(self.app.number_input, "Нижняя граница").set_value(.33)
        _widget(self.app.number_input, "Верхняя граница").set_value(.42)
        _widget(self.app.number_input, "Максимальная ширина диапазона").set_value(.12)
        _widget(self.app.text_area, "Как получен интервал").set_value("Учесть разброс независимых пусков.")
        self.click("Зафиксировать исходное решение")
        self.assertEqual(Store(self.database).get(self.attempt)["frozen"]["max_half_width"], .06)
        self.assertIn("Контрольные записи", [element.value for element in self.app.subheader])
        self.assertEqual(len(self.app.file_uploader), 1)
        self.upload("контрольный.mp4", fall_record(6, height=.76, restitution=.7),
                    setup="Масштаб в плоскости движения", ruler=True)
        self.assertIn("Самопроверка", [element.value for element in self.app.subheader])
        self.assertTrue(any("согласуется с указанным предиктивным интервалом" in m.value
                            for m in self.app.markdown))
        self.conclude()
        state = Store(self.database).get(self.attempt)
        self.assertEqual([record["role"] for record in state["records"]], ["preliminary"] * 5 + ["control"])

    def test_d04_requires_manual_measurement_then_opens_video(self):
        self.start("D04")
        self.assertFalse(self.app.file_uploader)
        self.model("Расчётная длина маятника", .994)
        self.click("Зафиксировать исходное решение")
        self.assertFalse(self.app.file_uploader)
        _widget(self.app.number_input, "Время по секундомеру").set_value(20.02)
        _widget(self.app.number_input, "Число полных колебаний").set_value(10)
        _widget(self.app.checkbox, "Секундомер использовался").check()
        _widget(self.app.text_area, "Как вы измеряли").set_value("Десять полных колебаний, независимые часы.")
        _widget(self.app.number_input, "Стандартная неопределённость периода по секундомеру").set_value(.004)
        _widget(self.app.number_input, "Дополнительная стандартная неопределённость периода по видео").set_value(.002)
        self.click("Зафиксировать своё измерение")
        self.assertEqual(len(self.app.file_uploader), 1)
        for index, period in enumerate((2.000, 2.002, 2.004)):
            _widget(self.app.number_input, "Начальное отклонение").set_value(4.0)
            self.upload(f"маятник-{index}.mp4", pendulum_record(period, index), setup="Длина одинакова")
        self.assertIn("Самопроверка", [element.value for element in self.app.subheader])
        self.assertTrue(any("целиком внутри допуска" in m.value for m in self.app.markdown))
        self.conclude()
        state = Store(self.database).get(self.attempt)
        self.assertAlmostEqual(state["verification"]["value"], 2.002)
        self.assertTrue(all("period_s" in record["result"]["quantities"] for record in state["records"]))

    def test_registered_task_reuses_interface_profile(self):
        extra = replace(TASKS["D01"], id="TEST-FALL", title="Эксперимент для проверки реестра", min_control=1)
        key = (extra.id, extra.revision, extra.criterion_revision)
        with patch.dict(TASKS, {extra.id: extra}), patch.dict(TASK_VERSIONS, {key: extra}):
            self.app.run()
            self.start(extra.id)
            self.assertEqual(self.app.title[0].value, extra.title)
            self.model("Расчётное перемещение", FALL_HEIGHT)
            self.click("Зафиксировать исходное решение")
            self.upload("профиль.mp4", fall_record(), setup="Мяч отпущен из покоя")
            self.assertIn("Самопроверка", [element.value for element in self.app.subheader])
            self.conclude()
