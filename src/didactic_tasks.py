"""Редакции учебных задач и проверка полей, фиксируемых до контроля."""
from dataclasses import dataclass
from math import isfinite

ADJUSTMENT_SETTINGS = {
    "D06": "Расстояние от подвеса до крепления пружины, м",
    "D07": "Угол наклона к горизонту, °",
    "D08": "Полная масса противовеса, кг",
    "D09": "Высота отпускания центра первого шара над горизонтальным участком, м",
    "D10": "Диаметр шарика, м",
}


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    model: str
    revision: int = 1
    criterion_revision: int = 1
    brief: str = ""
    quantity: str = ""
    unit: str = ""
    min_preliminary: int = 0
    min_control: int = 1
    hints: tuple[str, ...] = ()
    target: float | None = None
    tolerance: float | None = None
    max_control_uncertainty: float | None = None
    independent_check: bool = False
    rule: str = ""
    public_id: str = ""
    min_cycles: int = 0

    @property
    def available(self):
        return bool(self.quantity)


TASKS = {task.id: task for task in (
    Task("D01", "Свободное падение", "fall", revision=2,
         brief="Выберите высоту, с которой мяч будет свободно падать ровно 0,40 с. "
         "Считайте высотой перемещение центра мяча от отпускания до первого касания. "
         "Примите g = 9,81 м/с². Сохраните расчёт, затем снимите три отдельных сброса. "
         "В каждом ролике покажите мяч в покое перед отпусканием и движение сразу после контакта.",
         quantity="fall_duration_s", unit="s", min_control=3, target=0.40, rule="duration_series",
         hints=("Что известно о движении мяча в момент отпускания?",
                "Найдите закон, связывающий перемещение и время при постоянном ускорении.",
                "При отпускании из покоя перемещение равно половине произведения ускорения на квадрат времени.")),
    Task("D02", "Отскоки мяча", "bounce",
         brief="Предскажите высоту первого отскока с новой близкой высоты сброса. "
         "Снимите не менее пяти предварительных сбросов с близких высот на одно и то же покрытие. "
         "Используйте один мяч и общий уровень отсчёта — центр мяча, покоящегося на покрытии. "
         "Сохраните расчёт и диапазон прогноза, затем отдельно проведите контрольный сброс.",
         quantity="first_bounce_height_m", unit="m", min_preliminary=5, rule="prediction_interval", public_id="D02.1",
         hints=("Какие две высоты надо измерить для каждого сброса?",
                "Сравните отношения высоты отскока к высоте сброса. Достаточно ли они устойчивы?",
                "В диапазоне прогноза учтите разброс нового сброса и проверьте, где задан нуль высот.")),
    Task("D02.2", "Потери энергии на разных покрытиях", "bounce",
         brief="Исследуйте, какая доля механической энергии теряется при первом отскоке одного мяча "
         "от разных покрытий. Сформулируйте гипотезу, зафиксируйте высоту сброса и снимите "
         "не менее трёх отдельных сбросов на каждое из двух или более покрытий.",
         quantity="first_bounce_height_m", unit="m", min_control=3, rule="surface_loss",
         hints=("В каких положениях вертикальная скорость равна нулю?",
                "Какие множители одинаковы в начальной и конечной потенциальной энергии?",
                "Сравните доли потерь и разброс повторов при одинаковой высоте сброса.")),
    Task("D02.3", "Отскок на 40 см", "bounce",
         brief="Рассчитайте высоту сброса, при которой первый отскок достигнет 40 см. "
         "Используйте пять предварительных сбросов одного мяча на одно покрытие и зафиксируйте "
         "расчёт до трёх независимых контрольных сбросов.",
         quantity="first_bounce_height_m", unit="m", min_preliminary=5, min_control=3,
         target=0.40, rule="bounce_height_target",
         hints=("Как связаны две высоты для одинаковых условий удара?",
                "Найдите диапазон высот, в котором оценённое отношение достаточно устойчиво.",
                "Выразите высоту отпускания через заданную высоту вершины первого отскока.")),
    Task("D03", "Бросок под углом", "projectile"),
    Task("D04", "Математический маятник", "pendulum",
         brief="Изготовьте нитяной маятник с полным периодом 2,00 с и проектным допуском ±0,04 с. "
         "Примите g = 9,81 м/с². Зафиксируйте расчёт до сборки. "
         "При отклонении до 5° измерьте период секундомером и снимите три отдельные записи "
         "не менее десяти полных колебаний с той же длиной.",
         quantity="period_s", unit="s", min_control=3, target=2.00, tolerance=0.04,
         max_control_uncertainty=0.020, independent_check=True, rule="period_series", min_cycles=10,
         hints=("Одинаково ли направление движения в начале и конце полного периода?",
                "Какой параметр маятника можно изменить для настройки периода?",
                "В модели T = 2π√(l/g). Выразите длину, измеряемую от подвеса до центра груза.")),
    Task("D05", "Пружинный маятник · изменение периода", "spring",
         brief="Увеличьте период колебаний одной пружины в заданное число раз (по умолчанию вдвое), "
         "изменяя полную массу груза. Измерьте исходный период, выведите соотношение масс с учётом "
         "массы пружины, затем проверьте рассчитанную настройку в безопасном диапазоне.",
         quantity="period_s", unit="s", min_preliminary=3, min_control=3, target=2.0,
         min_cycles=10, rule="spring_ratio",
         hints=("Какие детали движутся вместе со сменным грузом?",
                "Как связаны квадрат периода и эффективная масса при неизменной пружине?",
                "Составьте отношение периодов с учётом массы пружины и проверьте нагрузку.")),
    Task("D05.1", "Пружинный маятник · исследование зависимости", "spring",
         brief="Проверьте зависимость квадрата периода от полной подвешенной массы. Заранее запишите "
         "гипотезу и план. Возьмите не менее четырёх масс и двух отдельных записей на каждую, "
         "затем оцените наклон, остатки и динамическую жёсткость и сопоставьте её со статическим замером.",
         quantity="period_s", unit="s", min_control=2, min_cycles=8, rule="spring_series",
         hints=("Как преобразовать зависимость периода, чтобы сравнить её с прямой?",
                "Почему прямую не следует проводить принудительно через начало координат?",
                "Сравните динамическую жёсткость из наклона T²(m) и статическую из равновесных замеров.")),
    Task("D06", "Связанные маятники", "coupled", rule="adjustment", min_preliminary=1,
         quantity="envelope_peak_time_s", unit="s", target=10.0,
         brief="Настройте связанные маятники, чтобы первый выраженный максимум огибающей второго наступил "
               "через 10 с после отпускания первого. Измерьте время при исходном положении пружины, "
               "рассчитайте новое положение и проверьте его отдельным запуском.",
         hints=("Как отделить медленное изменение размаха от быстрых колебаний второго груза?",
                "Как меняется действие пружины при симметричном изменении плеча крепления?",
                "Для одинаковых маятников при слабой связи сравните произведения t·a².")),
    Task("D07", "Наклонная плоскость", "incline", rule="adjustment", min_preliminary=1,
         quantity="time_to_distance_s", unit="s", target=1.0,
         brief="Подберите угол, при котором скользящий брусок из покоя проходит 50 см за 1 с. "
               "Определите коэффициент трения скольжения в предварительном опыте и проверьте рассчитанный угол.",
         hints=("Какое ускорение необходимо при заданных расстоянии и времени?",
                "Спроецируйте силу тяжести и силу трения на ось вдоль плоскости.",
                "Решите уравнение a = g(sin α − μ cos α) и проверьте возможность старта из покоя.")),
    Task("D08", "Машина Атвуда", "atwood", rule="adjustment", min_preliminary=2,
         quantity="time_to_distance_s", unit="s", target=2.0,
         brief="Подберите противовес, чтобы известный груз из покоя поднялся на 40 см за 2 с. "
               "Проверьте поведение блока при разных противовесах и обоснуйте расчёт полной массы.",
         hints=("Как связаны ускорения двух грузов и какое ускорение нужно для подъёма?",
                "Какие эффекты реального блока могут быть заметны при малой разности масс?",
                "Сопоставьте результаты предварительных запусков с уравнением для движущей силы и полной инерции.")),
    Task("D09", "Столкновение шаров", "collision", rule="adjustment", min_preliminary=2,
         quantity="velocity2_after_m_s", unit="m/s",
         brief="Подберите высоту отпускания первого шара, чтобы после центрального удара второй, исходно "
               "неподвижный, получил заданную скорость. Сравните запуски с разных высот и определите "
               "коэффициент восстановления. Численную цель установят по натурным испытаниям.",
         hints=("Какие скорости нужно измерить в соседних с ударом окнах?",
                "Свяжите скорости через продольный импульс и коэффициент восстановления.",
                "Используйте предварительную связь между высотой отпускания и скоростью первого шара перед ударом.")),
    Task("D10", "Шарик в вязкой жидкости", "stokes", rule="adjustment", min_preliminary=1,
         quantity="terminal_speed_m_s", unit="m/s",
         brief="Подберите диаметр шарика для заданной установившейся скорости падения. "
               "Измерьте исходные диаметр и скорость. Сохраните материал, жидкость и температуру. "
               "Численную цель установят по натурным испытаниям.",
         hints=("По какому признаку можно выделить установившийся участок?",
                "Как меняется скорость Стокса при изменении диаметра в той же жидкости?",
                "Проверьте условия по числу Рейнольдса и отношению диаметра к ширине сосуда.")),
)}
# При новой редакции предыдущий объект остаётся в этом реестре.
TASK_VERSIONS = {(task.id, task.revision, task.criterion_revision): task for task in TASKS.values()}


def attempt_task(attempt):
    try:
        return TASK_VERSIONS[attempt["task_id"], attempt["task_revision"], attempt["criterion_revision"]]
    except KeyError:
        raise ValueError("Эта редакция задачи не поддерживается приложением.") from None


def number(value, title, *, optional=False, positive=False):
    if optional and value is None:
        return None
    if type(value) not in (int, float) or not isfinite(value) or value < 0 or (positive and value == 0):
        sign = "положительное" if positive else "неотрицательное"
        raise ValueError(f"{title} — укажите конечное {sign} число.")
    return float(value)


def words(value, title, *, optional=False):
    if isinstance(value, str) and len(value) <= 12000 and (value.strip() or optional):
        return value.strip()
    raise ValueError(f"{title} — заполните текстовое поле (до 12 000 знаков).")


def choice(value, options, title):
    if value not in options:
        raise ValueError(f"{title} — выберите вариант.")
    return value


def freeze_answer(task, answer):
    result = {
        "model": words(answer.get("model"), "Физическая модель"),
        "calculation": words(answer.get("calculation"), "Расчёт и план"),
    }
    if task.rule not in {"surface_loss", "spring_series"}:
        result["value"] = number(answer.get("value"), "Результат расчёта", positive=True)
    if task.rule == "adjustment":
        if task.id == "D07" and result["value"] >= 90:
            raise ValueError("Расчётный угол должен быть меньше 90°.")
        result["condition_delta"] = number(answer.get("condition_delta"), "Допуск настройки",
                                           optional=True, positive=True)
    if task.rule == "prediction_interval":
        for key, label in (
            ("drop_height_m", "Новая высота сброса"), ("low", "Нижняя граница прогноза"),
            ("high", "Верхняя граница прогноза"), ("max_half_width", "Полезная полуширина интервала"),
            ("condition_delta_m", "Допустимое отклонение высоты сброса"),
        ):
            result[key] = number(answer.get(key), label, positive=key != "low")
        if not result["low"] < result["high"] or not result["low"] <= result["value"] <= result["high"]:
            raise ValueError("Границы прогноза должны быть упорядочены и включать расчётную высоту.")
        result["basis"] = words(answer.get("basis"), "Обоснование интервала и допустимых отклонений")
        result["prediction_kind"] = choice(answer.get("prediction_kind"), ("true", "observed"), "Тип прогноза")
        result["dependence"] = choice(answer.get("dependence"),
                                      ("independent", "same_method", "unknown"), "Общие погрешности")
        result["coverage_factor"] = number(answer.get("coverage_factor"), "Коэффициент охвата контроля",
                                           optional=True, positive=True)
    if task.rule in {"surface_loss", "bounce_height_target"}:
        result["condition_delta_m"] = number(answer.get("condition_delta_m"), "Допуск высоты сброса", positive=True)
    if task.rule == "surface_loss":
        surfaces = answer.get("surfaces", [])
        if not isinstance(surfaces, (tuple, list)):
            raise ValueError("Укажите перечень покрытий.")
        surfaces = [words(item, "Покрытие") for item in surfaces]
        if len(set(item.casefold() for item in surfaces)) != len(surfaces) or len(surfaces) < 2:
            raise ValueError("Укажите не менее двух покрытий с разными названиями.")
        result["surfaces"] = surfaces
        result["drop_height_m"] = number(answer.get("drop_height_m"), "Общая высота сброса", positive=True)
        minimum = number(answer.get("min_loss_difference"), "Значимое различие долей", optional=True, positive=True)
        if minimum is not None and minimum >= 1:
            raise ValueError("Значимое различие долей должно быть меньше единицы.")
        result["min_loss_difference"] = minimum
    if task.rule == "spring_ratio":
        result["mass_tolerance_kg"] = number(answer.get("mass_tolerance_kg"), "Допуск массы", positive=True)
    if task.rule == "spring_series":
        masses = answer.get("masses_kg", [])
        positions = answer.get("static_readings_m", [])
        if (not isinstance(masses, (list, tuple)) or not isinstance(positions, (list, tuple))
                or len(masses) < 4 or len(positions) != len(masses)):
            raise ValueError("Укажите не менее четырёх масс и заполните соответствующие координаты равновесия.")
        masses = [number(value, "Полная подвешенная масса", positive=True) for value in masses]
        if len(set(masses)) != len(masses):
            raise ValueError("В серии нужны разные массы.")
        if any(type(value) not in (int, float) or not isfinite(value) for value in positions):
            raise ValueError("Укажите конечные координаты равновесия в метрах.")
        reverse = answer.get("static_return_m") or []
        if (not isinstance(reverse, (list, tuple)) or (reverse and len(reverse) != len(masses))
                or any(type(value) not in (int, float) or not isfinite(value) for value in reverse)):
            raise ValueError("Заполните все координаты при снятии нагрузки или оставьте весь столбец пустым.")
        result.update(masses_kg=masses, static_readings_m=list(positions),
                      static_return_m=list(reverse),
                      static_position_unc_m=number(answer.get("static_position_unc_m"),
                                                   "Неопределённость координаты", optional=True),
                      static_basis=words(answer.get("static_basis"), "Протокол статической сверки"),
                      dependence=choice(answer.get("dependence"), ("shared", "unknown"), "Общая шкала массы"))
    return result
