"""Поля съёмки и пробной цели для задач на настройку установки."""
from math import isfinite
from pathlib import Path

import streamlit as st

from src.didactic_media import video_timing
from src.didactic_tasks import ADJUSTMENT_SETTINGS


RECORD_GUIDES = {
    "D06": ("Измерьте исходное плечо крепления. Снимите покой, запуск только первого груза и рост со спадом "
            "размаха второго. Оба груза должны оставаться видимыми.",
            "Перенесите крепления на рассчитанное плечо и запишите такой же отдельный запуск."),
    "D07": ("Измерьте угол. Выберите участок свободного скольжения до упора и отметьте шкалу от верха к низу.",
            "Снимите покой, отпускание без толчка и несколько кадров после пересечения 50 см. "
            "Выберите первый кадр, в котором брусок свободен."),
    "D08": ("Снимите подъём одного и того же груза с разными полными массами противовеса. "
            "Выберите участок свободного движения до ограничителя.",
            "Снимите покой, отпускание и несколько кадров после подъёма на 40 см. Отслеживайте поднимаемый груз."),
    "D09": ("Снимите запуски с разных вертикальных высот. Поставьте второй шар в покое и выберите соседние "
            "с ударом окна на горизонтальном участке. Отметьте шкалу по направлению удара.",
            "Выставьте рассчитанную высоту и снимите новый центральный удар. Укажите короткие окна прямо до и "
            "после контакта. Исключите повторный удар и переход с наклона."),
    "D10": ("Измерьте диаметр, температуру, плотности и наименьший внутренний поперечный размер сосуда. "
            "Снимите шар вблизи оси сосуда и выберите участок равномерного спуска вдали от дна.",
            "Снимите отдельное падение выбранного шарика. Используйте ту же жидкость, материал и сосуд. "
            "Сверьте температуру и выберите установившийся участок."),
}
SETUP_LABELS = {
    "D06": "Плечи равны, второй груз исходно покоится, первый отпущен без толчка, камера неподвижна",
    "D07": "Брусок скользит, покрытие сохранено, пуск без толчка, шкала в плоскости движения",
    "D08": "Груз поднимается из покоя, нить натянута, шкала рядом с грузом, ход свободен",
    "D09": "Удар центральный на горизонтальном участке, второй шар исходно покоится, окна прилегают к удару",
    "D10": "Материал, жидкость и температура проверены, выбран свободный участок вдали от дна и поверхности",
}


def pilot_target(store, task, attempt):
    target = task.target if task.target is not None else attempt["settings"].get("pilot_target")
    if target is not None:
        caption = "Согласованная цель" if task.target is not None else "Пробная цель этой попытки"
        unit = "с" if task.unit == "s" else "м/с"
        st.caption(f"{caption} · {target:g} {unit}".replace(".", ","))
        if task.target is None:
            st.caption(attempt["settings"]["pilot_target_basis"])
        return True
    st.info("Численная цель ожидает натурных испытаний. Можно собирать предварительные записи и задать "
            "пробную скорость для этой попытки вместе с преподавателем.")
    with st.form("pilot_target"):
        value = st.number_input("Пробная целевая скорость, м/с", min_value=0.0, value=None, format="%.5f")
        tolerance = None
        saved_tolerance = attempt["settings"].get("pilot_tolerance")
        if saved_tolerance is None:
            tolerance = st.number_input(
                "Допустимое отклонение от целевой скорости, м/с", min_value=0.0, value=None, format="%.5f",
                help="Если значение ещё не согласовано с преподавателем, оставьте поле пустым.",
            )
        else:
            formatted_tolerance = format(saved_tolerance, "g").replace(".", ",")
            st.caption(f"Ранее заданное отклонение — {formatted_tolerance} м/с.")
        basis = st.text_input("Основание пробной цели", max_chars=500)
        if st.form_submit_button("Записать пробную цель"):
            try:
                store.set_pilot_target(attempt["id"], value, basis, tolerance=tolerance)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.rerun()
    return False


def setting_inputs(task, options, facts, key):
    facts["condition"] = st.text_input("Обозначение установки", max_chars=160, key=f"condition-{key}",
                                       help="Используйте одно обозначение для исходных и контрольных запусков.")
    facts["setting_value"] = _number(ADJUSTMENT_SETTINGS[task.id], key, "actual")
    if task.id in {"D08", "D09"}:
        label = "Полная масса поднимаемого груза, кг" if task.id == "D08" else "Масса первого шара, кг"
        options["mass1_kg"] = _number(label, key, "mass1")
    if task.id == "D09":
        options["mass2_kg"] = _number("Масса второго шара, кг", key, "mass2")
    if task.id == "D10":
        facts["temperature_c"] = st.number_input("Температура жидкости, °C", value=None, format="%.2f",
                                                 key=f"temperature-{key}")
        for name, label in (("sphere_density_kg_m3", "Плотность материала шарика, кг/м³"),
                            ("fluid_density_kg_m3", "Плотность жидкости, кг/м³"),
                            ("vessel_width_m", "Минимальный внутренний размер сосуда, м")):
            options[name] = _number(label, key, name)


def _number(label, key, field, *, value=None, format="%.5f"):
    return st.number_input(label, min_value=0.0, value=value, format=format, key=f"{field}-{key}")


@st.cache_data(show_spinner=False, max_entries=16)
def _clock(name, data):
    return video_timing(name, data)


def _inspect_frames(upload, key, fps_override):
    if upload is None or not st.checkbox("Посмотреть соседние кадры записи", key=f"inspect-{key}"):
        return
    from src.assisted_ui import preview_frames

    data = upload.getvalue()
    try:
        container_fps, count = _clock(upload.name, data)
        if count < 1:
            raise ValueError("Не удалось определить число кадров.")
        fps = fps_override or container_fps
        center = st.number_input("Номер кадра для просмотра", min_value=0, max_value=count - 1, step=1,
                                 key=f"frame-{upload.file_id}")
        previews = preview_frames(data, Path(upload.name).suffix.lower(), center)
        if not previews:
            raise ValueError("Кадр недоступен.")
        for column, (index, image, _, _) in zip(st.columns(len(previews)), previews):
            label = f"Кадр {index}"
            if isfinite(fps) and fps > 0:
                label += f" · {index / fps:.5f} с".replace(".", ",")
            column.image(image, caption=label)
    except (OSError, ValueError) as exc:
        st.warning(str(exc))


def processing_inputs(task, options, role, key, upload):
    _inspect_frames(upload, key, options.get("fps"))
    if task.id == "D09":
        st.write("Найдите удар в просмотре соседних кадров. Выберите два коротких участка "
                 "движения рядом с ударом, один до и один после. Кадры контакта оставьте между ними. "
                 "Если файл замедлен, укажите фактическую частоту съёмки.")
        with st.expander("Пример границ участков"):
            st.write("На условной записи в 100 кадр/с контакт виден на кадрах 35–36. "
                     "Для кадров 30–34 до удара введите 0,30 и 0,35 с. "
                     "Для кадров 37–41 после удара введите 0,37 и 0,42 с. "
                     "Последняя граница задаёт время первого кадра за пределами участка.")
        for field, label in (("before_s", "до удара"), ("after_s", "после удара")):
            left, right = st.columns(2)
            with left:
                start = _number(f"Начало участка {label}, с", key, f"{field}-start")
            with right:
                end = _number(f"Конец участка {label}, с", key, f"{field}-end")
            if start is not None and end is not None:
                options[field] = [start, end]
        return
    if task.id == "D06" or (task.id in {"D07", "D08"} and role == "control"):
        st.caption("Укажите время первого свободного кадра по физической частоте съёмки. "
                   "Оставьте в записи около 0,3 с покоя до отпускания.")
        release = _number("Время отпускания, с", key, "release")
        if release is not None:
            options["observation"] = {"release_s": release}
    else:
        left, right = st.columns(2)
        with left:
            options["start_s"] = _number("Начало участка движения, с", key, "start", value=0.0)
        with right:
            options["end_s"] = _number("Конец участка движения, с", key, "end")
