"""Локальный учебный интерфейс Lab Tracking. Измерения и состояние хранит src.didactic."""
from __future__ import annotations

from base64 import b64encode
from datetime import datetime
from io import BytesIO
from os import environ
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image
import streamlit as st

from src.didactic import TASKS, Store, check, preview_video, usable_preliminary
from src.didactic_adjustment_ui import RECORD_GUIDES, SETUP_LABELS, pilot_target, processing_inputs, setting_inputs
from src.didactic_media import MAX_SECONDS, MAX_UPLOAD_MIB, VIDEO_SUFFIXES
from src.didactic_tasks import ADJUSTMENT_SETTINGS, attempt_task


ROOT = Path(__file__).resolve().parent
DB_PATH = Path(environ.get("LAB_TRACKING_DB", ROOT / "data/results/didactic/attempts.sqlite3"))
REVIEW_PATH = Path(environ.get("LAB_TRACKING_REVIEW_DIR", ROOT / "data/results/assisted"))
VIDEO_FORMATS = sorted(suffix[1:] for suffix in VIDEO_SUFFIXES)
VIDEO_LIMIT = MAX_UPLOAD_MIB * 1024**2
BOUNCE_PREDICTIONS = {"prediction_interval", "bounce_height_target"}
SPRING_RULES = {"spring_ratio", "spring_series"}
CONTROL_TARGETS = {"duration_series": ("tolerance_s", "Допустимое отклонение времени, с"),
                   "bounce_height_target": ("height_tolerance_m", "Допустимое отклонение высоты от цели, м")}
GUIDE = {
    "fall": "Снимите неподвижный мяч, отпускание и первое касание с фиксированной камеры. "
           "Отпускайте без толчка. Поставьте мягкий лоток и держите зону падения свободной. "
           "Начните запись заранее, оставьте мяч видимым до и после касания.",
    "bounce": "Используйте одноцветный мяч, неподвижное горизонтальное покрытие, штатив и мерный отрезок "
           "в плоскости движения. Снимите неподвижный мяч перед сбросом, первый удар, вершину первого отскока "
           "и спуск после вершины. Второе касание и несколько кадров покоя помогают проверить уровень. "
           "Отсчитывайте обе высоты от уровня центра при первом касании.",
    "pendulum": "Закрепите опору и нить, освободите путь груза. Используйте синюю метку на подвесе, жёлтую или "
           "жёлто-зелёную на грузе и неподвижную камеру. Отпустите груз при отклонении до 5°. "
           "Каждая из трёх записей при одной длине должна содержать не менее десяти полных колебаний.",
    "spring": "Закрепите штатив и пружину, положите под грузом страховочный лоток. "
              "Меняйте нагрузку на остановленной пружине. Взвесьте всё, что движется вместе с грузом. "
              "Поместите яркую метку на груз, снимайте сбоку и исключите раскачивание.",
}
QUANTITY_LABELS = {
    "fall_duration_s": "Время свободного падения", "drop_height_m": "Высота сброса",
    "first_bounce_height_m": "Высота первого отскока", "period_s": "Полный период",
    "g_m_s2": "Ускорение свободного падения", "restitution_height": "Коэффициент восстановления по высотам",
    "restitution_time": "Коэффициент восстановления по времени полёта",
    "stiffness_n_m": "Динамическая оценка жёсткости", "first_bounce_energy_loss_fraction": "Доля потерь энергии",
    "envelope_peak_time_s": "Время до первого максимума огибающей второго груза",
    "beat_period_s": "Полный период биений по модели нормальных мод",
    "frequency_in_hz": "Синфазная частота", "frequency_anti_hz": "Противофазная частота",
    "time_to_distance_s": "Время прохождения заданного расстояния",
    "acceleration_m_s2": "Проекция ускорения на ось трека", "mu": "Коэффициент трения скольжения",
    "velocity1_before_m_s": "Скорость первого шара перед ударом вдоль шкалы",
    "velocity2_before_m_s": "Скорость второго шара перед ударом вдоль шкалы",
    "velocity1_after_m_s": "Скорость первого шара после удара вдоль шкалы",
    "velocity2_after_m_s": "Скорость второго шара после удара вдоль шкалы",
    "restitution": "Коэффициент восстановления", "terminal_speed_m_s": "Установившаяся скорость падения",
    "reynolds": "Оценка числа Рейнольдса", "viscosity_pa_s": "Расчётная вязкость в приближении Стокса",
}
COMPONENT_LABELS = {
    "fit": "Подгонка", "fit_or_scatter": "Подгонка или разброс", "fps": "Шкала времени",
    "length": "Измерение длины", "ruler_length": "Длина мерного отрезка", "ruler_click": "Разметка кадра",
    "contact_selection": "Выбор момента контакта", "scatter": "Разброс", "release": "Отпускание",
    "contact": "Касание", "event_resolution": "Разрешение событий", "floor_contact": "Уровень контакта",
    "contact_deformation": "Деформация при контакте", "release_selection": "Выбор момента отпускания",
    "ruler_clicks": "Разметка кадра",
    "release_mark": "Разметка отпускания", "envelope_sampling": "Разрешение вершины огибающей",
    "crossing_sampling": "Кадры вокруг пересечения", "tracking": "Разрешение координат",
}
STATUS_LABELS = {
    "ok": "Обработка завершена", "needs_measurement": "Нужны дополнительные замеры",
    "unusable": "Запись не подходит для измерения", "error": "Ошибка обработки",
}
UNIT_LABELS = {"s": "с", "m": "м", "m/s²": "м/с²", "m/s": "м/с", "Hz": "Гц", "Pa·s": "Па·с",
               "N/m": "Н/м", "kg": "кг", "1": ""}
PROVENANCE_LABELS = {"own": "Своя запись", "provided": "Запись преподавателя", "demo": "Синтетическое видео"}
EVENT_LABELS = {
    "create": "Создана попытка", "created": "Создана попытка", "freeze": "Зафиксирован исходный расчёт",
    "frozen": "Зафиксирован исходный расчёт", "hint": "Открыта подсказка", "verify": "Сохранена ручная проверка",
    "verified": "Сохранена ручная проверка", "recorded": "Добавлена запись",
    "reflect": "Сохранён вывод", "reflected": "Сохранён вывод",
    "pilot_target_set": "Записана пробная цель",
}

st.set_page_config(page_title="Lab Tracking", page_icon="⚗️", layout="wide")

RULER_PICKER = st.components.v2.component(
    "lab_tracking_ruler_picker",
    html='<p id="picker-help">Стрелки перемещают курсор, Shift со стрелкой перемещает на 10 пикселей. '
         'Enter или пробел ставит точку.</p>'
         '<canvas tabindex="0" role="application" aria-describedby="picker-help" '
         'aria-label="Первый кадр для разметки мерного отрезка"></canvas>'
         '<p role="status"></p>'
         '<button type="button">Сбросить точки</button>',
    css="""
        canvas { display: block; max-width: 100%; max-height: 65vh; margin-inline: auto;
                 object-fit: contain; cursor: crosshair; border-radius: .45rem; }
        canvas:focus-visible { outline: 2px solid #136C59; outline-offset: 3px; }
        p { margin: .25rem 0; font-size: .875rem; }
        button { padding: .35rem .7rem; margin-top: .5rem; border: 1px solid #D8E5DB;
                 color: #182823; border-radius: .4rem; background: #FBFCFA; cursor: pointer; }
    """,
    js="""
        export default function({ parentElement, data, setStateValue }) {
            const canvas = parentElement.querySelector('canvas');
            const reset = parentElement.querySelector('button');
            const status = parentElement.querySelector('[role="status"]');
            const context = canvas.getContext('2d');
            const image = new Image();
            const maximum = data.maximum || 2;
            if (data.label) canvas.setAttribute('aria-label', data.label);
            let points = [...data.points];
            let cursor = points.at(-1) || [.5, .5];
            let focused = canvas.getRootNode().activeElement === canvas;

            function showCursor() {
                const x = Math.round(cursor[0] * Math.max(0, (data.width || canvas.width) - 1));
                const y = Math.round(cursor[1] * Math.max(0, (data.height || canvas.height) - 1));
                status.textContent = `Курсор X ${x}, Y ${y} пикс. Отмечено ${points.length} из ${maximum} точек.`;
            }

            function draw() {
                if (!image.complete || !image.naturalWidth) return;
                canvas.width = image.naturalWidth;
                canvas.height = image.naturalHeight;
                const scale = canvas.width / canvas.getBoundingClientRect().width;
                context.drawImage(image, 0, 0);
                context.strokeStyle = '#ffffff';
                context.lineWidth = 3 * scale;
                if (data.roi) {
                    const [l, t, r, b] = data.roi;
                    context.save();
                    context.strokeStyle = '#22c3a0';
                    context.setLineDash([6 * scale, 4 * scale]);
                    context.strokeRect(l * canvas.width, t * canvas.height,
                                       (r - l) * canvas.width, (b - t) * canvas.height);
                    context.restore();
                }
                if (points.length === 2) {
                    context.beginPath();
                    context.moveTo(points[0][0] * canvas.width, points[0][1] * canvas.height);
                    context.lineTo(points[1][0] * canvas.width, points[1][1] * canvas.height);
                    context.stroke();
                }
                points.forEach(([x, y], i) => {
                    const px = x * canvas.width;
                    const py = y * canvas.height;
                    context.fillStyle = '#136c59';
                    context.beginPath();
                    context.arc(px, py, 11 * scale, 0, 2 * Math.PI);
                    context.fill();
                    context.stroke();
                    context.font = `bold ${13 * scale}px sans-serif`;
                    context.textAlign = 'center';
                    context.textBaseline = 'middle';
                    context.fillStyle = '#ffffff';
                    context.fillText(String(i + 1), px, py);
                });
                if (focused) {
                    const x = cursor[0] * canvas.width;
                    const y = cursor[1] * canvas.height;
                    const radius = 9 * scale;
                    context.beginPath();
                    context.moveTo(x - radius, y);
                    context.lineTo(x + radius, y);
                    context.moveTo(x, y - radius);
                    context.lineTo(x, y + radius);
                    context.strokeStyle = '#182823';
                    context.lineWidth = 4 * scale;
                    context.stroke();
                    context.strokeStyle = '#ffffff';
                    context.lineWidth = 2 * scale;
                    context.stroke();
                }
            }

            function placePoint(point) {
                cursor = point;
                points = points.length < maximum ? [...points, point] : [point];
                draw();
                showCursor();
                setStateValue('points', points);
            }

            image.onload = () => {
                draw();
                if (focused) showCursor();
            };
            image.src = data.image;
            const resize = new ResizeObserver(draw);
            resize.observe(canvas);
            canvas.onclick = function(event) {
                const { left, top, width, height } = canvas.getBoundingClientRect();
                placePoint([(event.clientX - left) / width, (event.clientY - top) / height]);
            };
            canvas.onfocus = () => {
                focused = true;
                draw();
                showCursor();
            };
            canvas.onblur = () => {
                focused = false;
                draw();
            };
            canvas.onkeydown = (event) => {
                const directions = { ArrowLeft: [-1, 0], ArrowRight: [1, 0],
                                     ArrowUp: [0, -1], ArrowDown: [0, 1] };
                if (event.altKey || event.ctrlKey || event.metaKey) return;
                if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault();
                    if (!event.repeat) placePoint(cursor);
                    return;
                }
                const direction = directions[event.key];
                if (!direction) return;
                event.preventDefault();
                const step = event.shiftKey ? 10 : 1;
                const limits = [(data.width || canvas.width) - 1, (data.height || canvas.height) - 1];
                cursor = cursor.map((value, axis) => {
                    const limit = limits[axis];
                    const pixel = Math.round(value * limit) + step * direction[axis];
                    return limit > 0 ? Math.max(0, Math.min(limit, pixel)) / limit : 0;
                });
                draw();
                showCursor();
            };
            reset.onclick = () => {
                points = [];
                draw();
                status.textContent = 'Точки сброшены.';
                setStateValue('points', points);
            };
            return () => resize.disconnect();
        }
    """,
)


def display_number(value, format_spec=".5g"):
    return "—" if value is None else format(value, format_spec).replace(".", ",")


def timestamp(value):
    if not value:
        return ""
    time = datetime.fromisoformat(value)
    return time.astimezone(ZoneInfo("Europe/Minsk")).strftime("%d.%m.%Y %H:%M:%S")


def navigate(*, task_id=None, attempt_id=None):
    st.session_state.pop("ruler_preview", None)
    st.query_params.clear()
    if attempt_id:
        st.query_params["attempt"] = attempt_id
    elif task_id:
        st.query_params["task"] = task_id
    st.rerun()


def catalog():
    st.title("Lab Tracking")
    st.caption("Учебная лаборатория по механике")
    with st.expander("Продолжить сохранённую попытку"):
        attempt_code = st.text_input("Код попытки")
        if st.button("Открыть попытку", disabled=not attempt_code.strip()):
            navigate(attempt_id=attempt_code.strip())
    if st.button("Анализ видео с уточнениями", key="open-assisted-analysis"):
        st.query_params["mode"] = "analysis"
        st.rerun()
    st.markdown("### Экспериментальные задачи")
    st.write("Выберите задачу, спланируйте опыт и проверьте результат по собственным видеозаписям.")
    tasks = tuple(TASKS.values())
    bounce = [task for task in tasks if task.available and task.model == "bounce"]
    others = [task for task in tasks if task.available and task.model != "bounce"]
    planned = [task for task in tasks if not task.available]
    for offset in range(0, len(others), 2):
        task_cards(others[offset:offset + 2])
    if bounce:
        st.markdown("#### Отскоки мяча")
        for offset in range(0, len(bounce), 3):
            task_cards(bounce[offset:offset + 3])
    st.markdown("### В подготовке")
    for index in range(0, len(planned), 2):
        for column, task in zip(st.columns(2), planned[index:index + 2]):
            with column, st.container(border=True):
                st.write(f"**{task.public_id or task.id}** · {task.title}")
                if task.id == "D03":
                    st.caption("Учебная постановка обсуждается.")


def task_cards(tasks):
    for column, task in zip(st.columns(max(2, len(tasks)), border=True), tasks):
        with column, st.container(height="stretch", vertical_alignment="distribute"):
            st.caption(task.public_id or task.id)
            st.subheader(task.title)
            st.write(task.brief.partition(". ")[0])
            if task.rule == "adjustment" and task.target is None:
                st.caption("Пробную скорость выбирают с преподавателем.")
            if st.button("Открыть задачу", key=f"open-{task.id}", width="stretch"):
                navigate(task_id=task.public_id or task.id)


def start_attempt(store, task):
    st.subheader("Новая попытка")
    if task.rule == "duration_series":
        st.info("Если преподаватель ещё не задал допуск времени и коэффициент охвата, оставьте поля пустыми. "
                "Вы сможете измерить время и сравнить его с целью. Для проверки по допуску нужны согласованные значения.")
    elif task.rule == "adjustment" and task.target is None:
        st.info("Можно начать с пробных запусков. После них выберите вместе с преподавателем скорость и "
                "допустимое отклонение от неё. Если планируете проверку по допуску, согласуйте способ "
                "оценки точности в настройках ниже.")
    elif task.rule not in {"prediction_interval", "spring_series"}:
        st.info("До съёмки согласуйте с преподавателем настройки проверки. Без требуемого допуска "
                "или обоснованного коэффициента охвата формальная проверка будет ограничена. "
                "Настройки сохраняются при создании попытки.")
    with st.form("start_attempt"):
        alias = st.text_input("Псевдоним", max_chars=80, help="Имя и фамилия не нужны.")
        settings = spring_settings(task.rule) if task.rule in SPRING_RULES else {}
        if task.rule == "bounce_height_target":
            settings["safe_drop_height_m"] = st.number_input(
                "Безопасная предельная высота сброса, м", min_value=0.0, value=None, format="%.4f",
            )
            settings["safety_basis"] = st.text_area("Как проверена безопасная высота сброса", max_chars=2000,
                                                   help="Согласуйте высоту и место сброса с преподавателем.")
        if task.rule != "prediction_interval":
            with st.expander("Настройки проверки с преподавателем",
                             expanded=task.rule != "spring_series" and
                             not (task.rule == "adjustment" and task.target is None)):
                if task.rule in CONTROL_TARGETS:
                    name, label = CONTROL_TARGETS[task.rule]
                    settings[name] = st.number_input(
                        label, min_value=0.0, value=None, format="%.4f",
                        help="Если допуск ещё не согласован, оставьте поле пустым.",
                    )
                if task.rule == "spring_ratio":
                    settings["ratio_tolerance"] = st.number_input(
                        "Допустимое отклонение отношения периодов", min_value=0.0, value=None, format="%.4f",
                    )
                if task.rule == "adjustment" and task.target is not None:
                    unit = UNIT_LABELS[task.unit]
                    settings["pilot_tolerance"] = st.number_input(
                        f"Пробный допуск к цели, {unit}", min_value=0.0, value=None, format="%.5f",
                        help="Оставьте пустым, если допуск ещё не обоснован для установки.",
                    )
                settings["coverage_factor"] = st.number_input(
                    "Коэффициент охвата", min_value=1.0, value=None, step=0.1,
                    help="Укажите, если способ построения интервала согласован с преподавателем.",
                )
                settings["coverage_basis"] = st.text_input("Как выбран интервал и коэффициент охвата", max_chars=500)
        if st.form_submit_button("Создать попытку", type="primary"):
            try:
                attempt_id = store.create(task.id, alias, {key: v for key, v in settings.items() if v is not None})
            except ValueError as exc:
                st.error(str(exc))
            else:
                navigate(attempt_id=attempt_id)


def spring_settings(rule):
    st.markdown("**Пружина и рабочий диапазон**")
    st.caption("Проверьте с преподавателем допустимую нагрузку и полное удлинение от длины незагруженной пружины.")
    left, right = st.columns(2)
    with left:
        safe_mass = st.number_input("Предельная полная подвешенная масса, кг", min_value=0.0, value=None, format="%.4f")
    with right:
        safe_travel = st.number_input("Предельное полное удлинение пружины, м", min_value=0.0, value=None, format="%.4f")
    settings = {"safe_mass_kg": safe_mass, "safe_travel_m": safe_travel,
                "safety_basis": st.text_area("Как проверен безопасный линейный диапазон", max_chars=2000)}
    settings["spring_mass_kg"] = st.number_input("Масса пружины, кг", min_value=0.0, value=None, format="%.5f")
    if rule == "spring_ratio":
        settings["period_factor"] = st.number_input(
            "Во сколько раз должен измениться период", min_value=0.0, value=2.0, format="%.3f",
        )
    with st.expander("Точность взвешивания пружины"):
        settings["spring_mass_unc_kg"] = st.number_input(
            "Стандартная неопределённость массы пружины, кг", min_value=0.0, value=None, format="%.5f",
        )
    return settings


def hints_panel(store, attempt, task):
    with st.expander("Подсказки"):
        shown = sum(event["kind"] == "hint" for event in attempt["events"])
        for level in range(1, min(shown, len(task.hints)) + 1):
            st.markdown(f"**{level}.** {task.hints[level - 1]}")
        if shown < len(task.hints) and st.button("Открыть следующую подсказку", key="hint"):
            try:
                store.hint(attempt["id"], shown + 1)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.rerun()


def show_frozen(task, answer, verification):
    with st.expander("Зафиксированное решение"):
        st.write(answer["model"])
        st.write(answer["calculation"])
        labels = {"prediction_interval": "Прогноз высоты отскока", "duration_series": "Расчётная высота",
                  "period_series": "Исходный выбор длины", "bounce_height_target": "Расчётная высота сброса",
                  "spring_ratio": "Проектная полная подвешенная масса"}
        if "value" in answer:
            label = labels.get(task.rule, "Численный результат расчёта")
            unit = " кг" if task.rule == "spring_ratio" else " м" if task.rule in labels else ""
            if task.rule == "adjustment":
                label = ADJUSTMENT_SETTINGS[task.id]
            st.write(f"**{label}** · {display_number(answer['value'])}{unit}")
        if task.rule == "adjustment" and answer.get("condition_delta") is not None:
            st.write(f"**Допуск настройки** · ±{display_number(answer['condition_delta'])}")
        if task.rule == "prediction_interval":
            st.write(f"**Контрольная высота сброса** · {display_number(answer['drop_height_m'])} м")
            st.write(f"**Интервал прогноза** · {display_number(answer['low'])}–{display_number(answer['high'])} м")
            st.write(f"**Допуск высоты сброса** · ±{display_number(answer['condition_delta_m'])} м")
            st.write(answer["basis"])
        if task.rule == "bounce_height_target":
            st.write(f"**Допуск высоты сброса** · ±{display_number(answer['condition_delta_m'])} м")
        if task.rule == "surface_loss":
            st.write("**Покрытия** · " + ", ".join(answer["surfaces"]))
            st.write(f"**Высота сброса** · {display_number(answer['drop_height_m'])} м")
        if task.rule == "spring_series":
            rows = [{"Полная масса, кг": display_number(mass), "При нагрузке, м": display_number(position)}
                    for mass, position in zip(answer["masses_kg"], answer["static_readings_m"])]
            for row, position in zip(rows, answer.get("static_return_m", [])):
                row["При снятии нагрузки, м"] = display_number(position)
            st.table(rows)
            st.write(answer["static_basis"])
        if verification:
            st.write(f"**Период по секундомеру** · {display_number(verification['value'])} с")
            st.write(verification["basis"])


def freeze_form(store, attempt, task):
    headings = {"duration_series": "Расчёт высоты", "prediction_interval": "Прогноз до контрольного сброса",
                "period_series": "Проектный расчёт", "surface_loss": "План сравнения покрытий",
                "bounce_height_target": "Расчёт высоты сброса", "spring_ratio": "Расчёт новой нагрузки",
                "spring_series": "Гипотеза и статические измерения"}
    labels = {"duration_series": "Расчётное перемещение центра мяча, м",
              "prediction_interval": "Прогноз высоты первого отскока, м",
              "period_series": "Расчётная длина маятника от подвеса до центра груза, м",
              "bounce_height_target": "Расчётное перемещение до первого касания, м",
              "spring_ratio": "Расчётная полная подвешенная масса, кг"}
    st.subheader(headings.get(task.rule, "Самостоятельный расчёт"))
    if task.rule == "prediction_interval":
        st.caption("Выберите новую высоту, близкую к предварительной серии, и измерьте её до пуска. "
                   "Сформулируйте прогноз до контрольного сброса.")
        with st.expander("Как записать прогноз"):
            st.write("Запишите одну ожидаемую высоту и диапазон, в который, по вашему мнению, "
                     "попадёт следующий отскок. Для выбора границ сравните разброс предварительных измерений.")
            st.write("Например, для прогноза 0,30 м можно записать диапазон от 0,27 до 0,33 м, "
                     "если такой разброс обоснован измерениями. Ширина этого диапазона 0,06 м.")
    if task.rule == "period_series":
        st.caption("Длину считайте от точки подвеса до центра груза.")
    if task.rule == "bounce_height_target":
        st.caption("Проверьте, охватывает ли предварительная серия выбранную высоту сброса. "
                   "Зафиксируйте расчёт до контрольных сбросов.")
        st.caption(f"Согласованный предел высоты сброса · {display_number(attempt['settings']['safe_drop_height_m'])} м.")
    if task.rule == "spring_ratio":
        st.caption("Рассчитайте полную подвешенную массу, включая держатель. Сопоставьте расчёт с безопасным "
                   "диапазоном до контрольных колебаний.")
    series_size = 0
    if task.rule == "spring_series":
        st.caption("Укажите статические измерения равновесия при одних и тех же массах. После фиксации плана "
                   "и этих данных загрузите по два отдельных видео с каждой массой.")
        series_size = st.number_input("Число разных масс в серии", min_value=4, max_value=20, value=4)
    with st.form("freeze_answer"):
        model = st.text_area("Физический закон или модель и причина выбора", max_chars=4000)
        calculation = st.text_area("Расчёт, допущения и план проверки", max_chars=8000)
        answer = {"model": model, "calculation": calculation}
        if task.rule not in {"surface_loss", "spring_series"}:
            label = f"Расчётная настройка · {ADJUSTMENT_SETTINGS[task.id]}" if task.rule == "adjustment" else labels.get(
                task.rule, "Численный результат расчёта")
            answer["value"] = st.number_input(label, min_value=0.0,
                                              value=None, format="%.5f")
        if task.rule == "adjustment":
            answer["condition_delta"] = st.number_input("Пробный допуск настройки в тех же единицах", min_value=0.0,
                                                        value=None, format="%.5f")
        if task.rule == "prediction_interval":
            left, right = st.columns(2)
            with left:
                answer["drop_height_m"] = st.number_input("Запланированная высота сброса, м", min_value=0.0,
                                                         value=None, format="%.4f")
            with right:
                answer["condition_delta_m"] = st.number_input("Допустимое отклонение высоты сброса, м", min_value=0.0,
                                                              value=None, format="%.4f")
            left, right = st.columns(2)
            with left:
                answer["low"] = st.number_input("Нижняя граница прогноза, м", min_value=0.0, value=None, format="%.4f")
            with right:
                answer["high"] = st.number_input("Верхняя граница прогноза, м", min_value=0.0, value=None, format="%.4f")
            max_width = st.number_input(
                "Максимальная ширина диапазона, м", min_value=0.0, value=None, format="%.4f",
                help="Согласуйте с преподавателем, насколько широким может быть прогноз, чтобы он оставался полезным.",
            )
            answer["max_half_width"] = None if max_width is None else max_width / 2
            answer["basis"] = st.text_area("Как получен интервал и какой разброс он учитывает", max_chars=4000)
            with st.expander("Правило сравнения с преподавателем"):
                kinds = {"observed": "Что покажет измерение той же установкой", "true": "Физическая высота отскока"}
                answer["prediction_kind"] = st.radio("Для какой величины построен интервал", kinds, format_func=kinds.get)
                dependencies = {"same_method": "Та же шкала и измерительная процедура",
                                "independent": "Независимые измерительные источники", "unknown": "Связь не выяснена"}
                answer["dependence"] = st.selectbox("Связь предварительного и контрольного измерений", dependencies,
                                                   format_func=dependencies.get)
                answer["coverage_factor"] = st.number_input("Коэффициент охвата для физической высоты", min_value=1.0,
                                                            value=None, step=0.1)
        if task.rule in {"surface_loss", "bounce_height_target"}:
            answer["condition_delta_m"] = st.number_input(
                "Допустимое отклонение высоты сброса, м", min_value=0.0, value=None, format="%.4f",
            )
        if task.rule == "surface_loss":
            surfaces = st.text_area("Покрытия для сравнения · по одному на строку", max_chars=1000,
                                    placeholder="Плитка\nДерево")
            answer["surfaces"] = [line.strip() for line in surfaces.splitlines() if line.strip()]
            answer["drop_height_m"] = st.number_input("Общая высота сброса, м", min_value=0.0,
                                                     value=None, format="%.4f")
            difference = st.number_input("Минимальная полезная разница доли потерь, процентных пунктов",
                                         min_value=0.0, max_value=100.0, value=None, format="%.2f")
            answer["min_loss_difference"] = None if difference is None else difference / 100
        if task.rule == "spring_ratio":
            answer["mass_tolerance_kg"] = st.number_input(
                "Допустимое отклонение полной подвешенной массы, кг", min_value=0.0, value=None, format="%.5f",
            )
        if task.rule == "spring_series":
            answer.update(spring_static_measurements(series_size))
        st.caption("После фиксации исходное решение сохраняется. Исправление можно проверить в новой попытке.")
        if st.form_submit_button("Зафиксировать исходное решение", type="primary"):
            try:
                store.freeze(attempt["id"], answer)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.rerun()


def spring_static_measurements(count):
    masses, positions, return_positions = [], [], []
    for index in range(1, count + 1):
        mass, position, back = st.columns(3)
        with mass:
            masses.append(st.number_input(f"Полная масса {index}, кг", min_value=0.0, value=None, format="%.5f"))
        with position:
            positions.append(st.number_input(f"Координата равновесия {index}, м", value=None, format="%.5f"))
        with back:
            return_positions.append(st.number_input(f"Координата при снятии нагрузки {index}, м", value=None,
                                                    format="%.5f"))
    st.caption("При снятии грузов используйте тот же нуль. Если этот ход не измеряли, оставьте весь столбец пустым.")
    uncertainty = st.number_input("Стандартная неопределённость координаты равновесия, м",
                                  min_value=0.0, value=None, format="%.5f")
    basis = st.text_area("Ось отсчёта и сравнение при нагрузке и снятии грузов", max_chars=4000)
    dependencies = {"shared": "Те же массы и весы в статике и в динамике",
                    "unknown": "Связь измерений массы не выяснена"}
    dependence = st.selectbox("Общие измерения", dependencies, format_func=dependencies.get)
    return {"masses_kg": masses, "static_readings_m": positions, "static_position_unc_m": uncertainty,
            "static_return_m": return_positions if any(value is not None for value in return_positions) else None,
            "static_basis": basis, "dependence": dependence}


def verify_pendulum(store, attempt):
    st.subheader("Сборка и собственная проверка")
    st.write("Измерьте секундомером время нескольких полных колебаний. Удобно начать отсчёт в крайнем "
             "положении. Одно полное колебание заканчивается, когда груз возвращается в то же крайнее положение.")
    st.caption("Введите общее время по секундомеру и число колебаний. Приложение само вычислит период. "
               "Для ручного замера используйте секундомер, а видеоанализ посчитает период отдельно.")
    with st.form("verify_pendulum"):
        left, right = st.columns(2)
        with left:
            elapsed = st.number_input("Время по секундомеру, с", min_value=0.0, value=None, format="%.4f")
        with right:
            cycles = st.number_input("Число полных колебаний", min_value=1, value=None, step=1)
        independent = st.checkbox("Секундомер использовался независимо от видеоанализа")
        with st.expander("Точность проверки с преподавателем"):
            uncertainty = st.number_input("Стандартная неопределённость периода по секундомеру, с", min_value=0.0,
                                          value=None, format="%.4f")
            extra = st.number_input("Дополнительная стандартная неопределённость периода по видео, с", min_value=0.0,
                                    value=None, format="%.4f", help="Например, вклад окна, амплитуды и геометрии.")
        basis = st.text_area("Как вы измеряли полные колебания и учитывали неопределённость", max_chars=4000)
        if st.form_submit_button("Зафиксировать своё измерение", type="primary"):
            try:
                store.verify(attempt["id"], {"elapsed_s": elapsed, "cycles": cycles, "value": None,
                                            "uncertainty": uncertainty, "video_extra_uncertainty": extra,
                                            "basis": basis, "independent": independent})
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.rerun()


def preview_image(upload, key):
    cached = st.session_state.get("ruler_preview")
    if cached and cached[0] == key:
        return cached[1:]
    frame = preview_video(upload.name, upload.getvalue())
    image = Image.fromarray(frame)
    width, height = image.size
    image.thumbnail((1536, 1536))
    output = BytesIO()
    image.save(output, format="JPEG", quality=90)
    jpeg = output.getvalue()
    st.session_state["ruler_preview"] = (key, jpeg, width, height)
    return jpeg, width, height


def ruler_measurement(upload, key):
    st.markdown("**Масштаб кадра**")
    if not upload:
        st.caption("Загрузите ролик, чтобы отметить мерный отрезок.")
        return None
    key = f"{key}-{upload.file_id}"
    try:
        jpeg, width, height = preview_image(upload, key)
    except (ValueError, OSError) as exc:
        st.error(f"Не удалось показать первый кадр. {exc}")
        return None
    st.caption("Отметьте два видимых деления линейки в плоскости движения, затем введите расстояние между ними.")
    manual = st.checkbox("Ввести координаты делений вручную", key=f"manual-{key}")
    point_key = f"points-{key}"
    if manual:
        st.caption("Начало координат в левом верхнем углу исходного кадра. X растёт вправо, Y — вниз.")
        st.image(jpeg, caption=f"Первый кадр · исходный размер {width} × {height} пикс.", width="stretch")
        columns = st.columns(2)
        coordinates = []
        for index, column in enumerate(columns, start=1):
            with column:
                x = st.number_input(f"X точки {index}, пикс.", min_value=0, max_value=width - 1, value=None, step=1,
                                    key=f"x-{index}-{key}")
                y = st.number_input(f"Y точки {index}, пикс.", min_value=0, max_value=height - 1, value=None, step=1,
                                    key=f"y-{index}-{key}")
                if x is not None and y is not None:
                    coordinates.append([x, y])
    else:
        previous = st.session_state.get(point_key)
        points = previous.get("points", []) if previous else []
        data = {"image": "data:image/jpeg;base64," + b64encode(jpeg).decode("ascii"),
                "points": points, "width": width, "height": height}
        picked = RULER_PICKER(key=point_key, data=data, default={"points": []}, on_points_change=lambda: None)
        coordinates = [[round(x * (width - 1)), round(y * (height - 1))] for x, y in (picked.points or [])]
        if coordinates:
            st.caption("   ·   ".join(f"{i}. ({x}, {y})" for i, (x, y) in enumerate(coordinates, start=1)))
    length = st.number_input("Длина мерного отрезка, м", min_value=0.0, value=None, format="%.5f", key=f"ruler-length-{key}")
    with st.expander("Точность масштаба с преподавателем"):
        length_unc = st.number_input("Стандартная неопределённость длины, м", min_value=0.0, value=None,
                                     format="%.5f", key=f"ruler-unc-{key}")
        click_unc = st.number_input("Неопределённость точки на кадре, пикс.", min_value=0.0, value=None,
                                    format="%.2f", key=f"click-unc-{key}")
    if len(coordinates) != 2 or coordinates[0] == coordinates[1] or not length:
        return None
    return {"points_px": coordinates, "length_m": length, "length_unc_m": length_unc, "click_unc_px": click_unc}


def tracking_presets(task, key):
    colors = {"default": "Жёлтая или жёлто-зелёная", "orange": "Оранжевая", "blue": "Синяя",
              "pixel7": "Жёлтый мяч на разметочной доске Pixel 7"}
    if task.model in {"fall", "bounce"}:
        fields = [("ball_preset", "Цвет мяча", 0)]
    elif task.model in {"pendulum", "spring"}:
        fields = [("bob_preset", "Цвет метки груза", 0)]
        if task.model == "pendulum":
            fields.append(("pivot_preset", "Цвет метки подвеса", 0))
    elif task.model in {"collision", "coupled"}:
        fields = [("ball1_preset", "Цвет метки объекта 1", 0), ("ball2_preset", "Цвет метки объекта 2", 2)]
        del colors["pixel7"]
    else:
        field = "block_preset" if task.model == "incline" else "ball_preset"
        fields = [(field, "Цвет отслеживаемого объекта", 0)]
        if task.model == "stokes":
            colors["small_dark"] = "Маленький тёмный силуэт на светлом фоне"
    presets = {}
    for column, (field, label, index) in zip(st.columns(len(fields)), fields):
        labels = colors if field != "pivot_preset" else {**colors, "default": "Синяя (штатная)"}
        presets[field] = column.selectbox(label, labels, index=index, format_func=labels.get, key=f"{field}-{key}")
    return presets


def control_counts(task, counts):
    rows = []
    for group, count in counts.items():
        progress = f"{count} из {task.min_control}"
        if task.rule == "surface_loss":
            progress = f"{group} — {progress}"
        elif task.rule == "spring_series":
            progress = f"{display_number(group)} кг — {progress}"
        rows.append(progress)
    return " · ".join(rows)


def upload_panel(store, attempt, task, role, *, counts=None):
    heading = "Предварительные записи" if role == "preliminary" else "Контрольные записи"
    st.subheader(heading)
    if task.rule == "adjustment":
        st.write(RECORD_GUIDES[task.id][role == "control"])
    elif role == "preliminary":
        if task.rule == "spring_ratio":
            st.write(f"Снимите {task.min_preliminary} отдельных запуска при одной исходной полной массе. "
                     f"Оставьте в каждом ролике не менее {task.min_cycles} полных колебаний.")
        else:
            st.write("Снимите серию сбросов с близких высот на одном покрытии. Сравните измеренные пары высот и выберите модель.")
    elif task.rule in BOUNCE_PREDICTIONS:
        st.write("Выполните новый сброс при зафиксированной высоте. Используйте тот же мяч, покрытие и уровень отсчёта.")
    elif task.rule == "surface_loss":
        st.write("Снимите по три отдельных сброса на каждое зафиксированное покрытие. "
                 "Используйте один мяч и одну высоту сброса.")
    elif task.rule in SPRING_RULES:
        st.write("Снимите отдельные запуски при зафиксированных массах. "
                 + ("Нужно три видео по десять полных колебаний или больше." if task.rule == "spring_ratio"
                    else "Нужно по два видео на каждую массу и не менее восьми полных колебаний в каждом."))
    else:
        st.write("Снимайте каждый повтор отдельно. Используйте одну настройку установки для всей контрольной серии.")
    relevant = [record for record in attempt["records"] if record["role"] == role]
    minimum = task.min_preliminary if role == "preliminary" else task.min_control
    if role == "preliminary":
        usable = usable_preliminary(task, relevant)
        st.caption(f"Пригодных записей для прогноза · {len(usable)} из необходимых {minimum}.")
        if usable and task.rule in BOUNCE_PREDICTIONS:
            st.table([{
                "Запись": record["name"],
                "Высота сброса, м": display_number(record["result"]["quantities"]["drop_height_m"]["value"]),
                "Первый отскок, м": display_number(record["result"]["quantities"][task.quantity]["value"]),
                "Мяч и покрытие": record["facts"]["condition"],
            } for record in usable])
        elif usable and task.rule == "spring_ratio":
            st.table([{
                "Запись": record["name"],
                "Полная подвешенная масса, кг": display_number(record["options"].get("mass_kg")),
                "Период, с": display_number(record["result"]["quantities"][task.quantity]["value"]),
            } for record in usable])
        elif usable and task.rule == "adjustment":
            keys = {"D07": ("acceleration_m_s2", "mu"), "D08": ("acceleration_m_s2",),
                    "D09": ("velocity1_before_m_s", "velocity2_after_m_s", "restitution")}
            st.table([{
                "Запись": record["name"], ADJUSTMENT_SETTINGS[task.id]: display_number(record["facts"]["setting_value"]),
                **{QUANTITY_LABELS[name]: display_number(record["result"]["quantities"].get(name, {}).get("value"))
                   for name in keys.get(task.id, (task.quantity,))},
            } for record in usable])
    elif task.rule != "duration_series" or not relevant:
        st.caption(f"Пригодных контрольных записей · {control_counts(task, counts)}.")
    for number, record in enumerate(relevant, start=1):
        show_record(record, task, number)
    if attempt["reflection"] or (role == "preliminary" and attempt["frozen"]):
        return

    with st.expander("Добавить видео", expanded=not relevant):
        upload_counter = f"upload-sequence-{attempt['id']}-{role}"
        key = f"{attempt['id']}-{role}-{st.session_state.get(upload_counter, 0)}"
        formats = ", ".join(ext.upper() for ext in VIDEO_FORMATS)
        st.caption(f"{formats}. Один отдельный дубль до {MAX_SECONDS} с по шкале файла и до {MAX_UPLOAD_MIB} МиБ.")
        upload = st.file_uploader("Видеозапись опыта", type=VIDEO_FORMATS, key=f"video-{key}",
                                  help="Для меньшего файла сократите запись или снимите в 720p с той же частотой кадров.",
                                  on_change=lambda: st.session_state.pop("ruler_preview", None))
        if upload and upload.size > VIDEO_LIMIT:
            st.error(f"Файл больше {MAX_UPLOAD_MIB} МиБ. Подготовьте более короткую запись опыта.")
            return
        st.caption("Выберите цвет метки на объекте, движение которого нужно измерить.")
        options = tracking_presets(task, key)
        field_errors = {}
        source_choices = {"own": "Реальная · своя запись", "provided": "Реальная · запись преподавателя",
                          "demo": "Синтетическая · для демонстрации"}
        provenance = st.selectbox("Происхождение файла", source_choices, format_func=source_choices.get, key=f"src-{key}")
        if role == "control":
            attestations = {
                "own": "Контрольная съёмка проведена после фиксации исходного решения",
                "provided": "До фиксации исходного решения мне не были известны контрольные измерения",
                "demo": "Использую этот ролик только для демонстрации контрольного этапа",
            }
            after_freeze = st.checkbox(attestations[provenance], key=f"after-{provenance}-{key}")
            field_errors["order"] = st.empty()
        else:
            after_freeze = False
        facts = {"provenance": provenance, "new_trial": after_freeze and provenance == "own",
                 "blind_control": after_freeze and provenance == "provided"}
        needs_ruler = task.model in {"bounce", "incline", "atwood", "collision", "stokes"}
        if needs_ruler:
            options["ruler"] = ruler_measurement(upload, key)
            field_errors["ruler"] = st.empty()
        if task.model == "pendulum":
            left, right = st.columns(2)
            with left:
                options["length_m"] = st.number_input("Длина от подвеса до центра груза, м", min_value=0.0,
                                                      value=None, format="%.4f", key=f"length-{key}")
            with right:
                facts["angle_deg"] = st.number_input("Начальное отклонение, °", min_value=0.0, max_value=180.0,
                                                     value=None, format="%.1f", key=f"angle-{key}")
        if task.model == "bounce":
            if task.rule == "surface_loss":
                facts["surface"] = st.selectbox("Покрытие в этой записи", attempt["frozen"]["surfaces"],
                                                key=f"surface-{key}", index=None)
                field_errors["surface"] = st.empty()
                facts["condition"] = st.text_input("Обозначение мяча", key=f"condition-{key}", max_chars=160,
                                                 help="Записывайте одинаковое обозначение для всех покрытий.")
            else:
                facts["condition"] = st.text_input("Мяч и покрытие", key=f"condition-{key}", max_chars=160,
                                                 help="Записывайте одинаковое обозначение для одной серии, например «Мяч А, плитка».")
            if role == "control":
                facts["drop_height_m"] = st.number_input("Фактическая высота отпускания по независимому замеру, м",
                                                         min_value=0.0, value=None, format="%.4f", key=f"drop-{key}",
                                                         help="Для сравнения покрытий можно взять высоту из видео, "
                                                              "если независимого замера нет.")
        if task.model == "spring":
            spring_record_inputs(attempt, task, key, options, facts)
            field_errors["mass"] = st.empty()
        if task.rule == "adjustment":
            setting_inputs(task, options, facts, key)
        setup_labels = {
            "fall": "Мяч отпущен из покоя, камера неподвижна, начало и первое касание видны",
            "bounce": "Масштаб в плоскости движения, сохранён общий нуль высот, первый отскок снят целиком",
            "pendulum": "Длина одинакова в серии, метки видны, камера смотрит в плоскость колебаний",
            "spring": "Пружина и крепление те же, размах мал, колебания в проверенном линейном диапазоне",
        }
        setup_label = SETUP_LABELS.get(task.id, setup_labels.get(task.model, "Условия проведения и съёмки опыта проверены"))
        facts["setup_verified"] = st.checkbox(setup_label,
                                               key=f"setup-{key}")
        timing = {"container": "Обычная запись, частота файла соответствует съёмке",
                  "override": "Укажу фактическую частоту съёмки вручную", "unknown": "Частота съёмки пока не проверена"}
        mode = st.selectbox("Шкала времени", timing, index=2, format_func=timing.get, key=f"clock-{key}")
        facts["timing_verified"] = mode != "unknown"
        if mode == "override":
            options["fps"] = st.number_input("Фактическая частота съёмки, кадр/с", min_value=0.0,
                                             value=None, format="%.3f", key=f"fps-{key}")
            facts["timing_verified"] = bool(options["fps"])
            field_errors["fps"] = st.empty()
        elif mode == "unknown":
            st.warning("Без проверенной частоты можно посмотреть измерения и график. "
                       "Для формальной самопроверки подтвердите частоту файла или введите фактическую частоту съёмки.")
        if task.rule == "adjustment":
            processing_inputs(task, options, role, key, upload)
            field_errors["event"] = st.empty()
        with st.expander("Дополнительные измерения и неопределённости"):
            if task.rule == "adjustment":
                if "observation" in options:
                    options["observation"]["release_unc_s"] = st.number_input(
                        "Стандартная неопределённость разметки отпускания, с", min_value=0.0, value=None,
                        format="%.5f", key=f"release-unc-{key}",
                    )
                if task.id == "D07":
                    options["angle_unc_deg"] = st.number_input("Стандартная неопределённость угла, °", min_value=0.0,
                                                                value=None, format="%.3f", key=f"angle-unc-{key}")
                if task.id == "D08":
                    options["pulley_equivalent_mass_kg"] = st.number_input(
                        "Эквивалентная масса блока I/R², кг", min_value=0.0, value=None,
                        format="%.5f", key=f"pulley-mass-{key}",
                    )
                if task.id == "D10":
                    options["diameter_unc_m"] = st.number_input("Стандартная неопределённость диаметра, м", min_value=0.0,
                                                                value=None, format="%.6f", key=f"diameter-unc-{key}")
            rel_unc = st.number_input("Относительная неопределённость частоты, %", min_value=0.0,
                                      value=None, format="%.4f", key=f"fps-unc-{key}")
            options["fps_rel_unc"] = None if rel_unc is None else rel_unc / 100
            if task.model == "pendulum":
                options["length_unc_m"] = st.number_input("Стандартная неопределённость длины, м", min_value=0.0,
                                                          value=None, format="%.4f", key=f"pendulum-unc-{key}")
            if task.model == "spring":
                options["mass_unc_kg"] = st.number_input("Стандартная неопределённость подвешенной массы, кг",
                                                        min_value=0.0, value=None, format="%.5f", key=f"mass-unc-{key}")
            if task.model == "bounce" and role == "control":
                facts["drop_height_unc_m"] = st.number_input("Стандартная неопределённость замера высоты отпускания, м",
                                                             min_value=0.0, value=None, format="%.4f", key=f"drop-unc-{key}")
            if task.model in {"fall", "bounce", "spring"} or task.rule == "adjustment":
                symbol = UNIT_LABELS.get(task.unit, task.unit)
                facts["extra_uncertainty"] = st.number_input(f"Дополнительная стандартная неопределённость, {symbol}",
                                                             min_value=0.0, value=None, format="%.4f", key=f"extra-{key}")
                facts["uncertainty_basis"] = st.text_input("Как оценён дополнительный вклад", max_chars=500, key=f"basis-{key}")
            if task.model in {"pendulum", "spring"}:
                boundary_a, boundary_b = st.columns(2)
                with boundary_a:
                    options["start_s"] = st.number_input("Начало окна, с", min_value=0.0, value=0.0,
                                                         format="%.3f", key=f"start-{key}")
                with boundary_b:
                    options["end_s"] = st.number_input("Конец окна, с", min_value=0.0, value=None,
                                                       format="%.3f", key=f"end-{key}")
        if upload and facts["timing_verified"] and rel_unc is None:
            st.caption("Для оценки неопределённости отметьте погрешность частоты в дополнительных измерениях, "
                       "если вы её проверили.")
        st.caption("Приложение удаляет временный видеофайл после обработки. В попытке сохраняются измерения и график.")
        process = st.button("Обработать запись", type="primary", key=f"process-{key}", disabled=not upload)
        validation_key = f"show-errors-{attempt['id']}-{role}"
        if process:
            st.session_state[validation_key] = True
        if upload and st.session_state.get(validation_key):
            errors = {}
            if role == "control" and not after_freeze:
                errors["order"] = "Подтвердите порядок проведения контрольного опыта."
            if needs_ruler and not options["ruler"]:
                errors["ruler"] = "Отметьте два разных деления и укажите длину мерного отрезка."
            if mode == "override" and not options["fps"]:
                errors["fps"] = "Укажите фактическую частоту съёмки."
            if task.rule == "surface_loss" and not facts["surface"]:
                errors["surface"] = "Выберите покрытие, на которое сбрасывали мяч."
            if task.model == "spring" and not options["mass_kg"]:
                errors["mass"] = "Укажите полную подвешенную массу."
            if task.id == "D09" and not {"before_s", "after_s"} <= options.keys():
                errors["event"] = "Укажите начало и конец участков до и после удара."
            elif (task.id == "D06" or (task.id in {"D07", "D08"} and role == "control")) and "observation" not in options:
                errors["event"] = "Укажите время видимого отпускания."
            if errors:
                for field, message in errors.items():
                    field_errors[field].error(message)
                st.error("Заполните недостающие поля перед обработкой.\n\n"
                         + "\n".join(f"- {message}" for message in errors.values()))
                return
            if not process:
                return
            try:
                with st.spinner("Идёт видеоанализ. Приложение измеряет движение по кадрам…", show_time=True):
                    source = "synthetic" if provenance == "demo" else "recorded"
                    store.add_video(attempt["id"], role, upload.name, upload.getvalue(), source, options, facts)
            except (ValueError, OSError) as exc:
                st.error(str(exc))
            else:
                st.session_state.pop("ruler_preview", None)
                st.session_state.pop(validation_key, None)
                st.session_state[upload_counter] = st.session_state.get(upload_counter, 0) + 1
                st.rerun()


def spring_record_inputs(attempt, task, key, options, facts):
    settings = attempt["settings"]
    st.caption(f"Согласованные пределы · {display_number(settings.get('safe_mass_kg'))} кг и "
               f"{display_number(settings.get('safe_travel_m'))} м полного удлинения.")
    left, right = st.columns(2)
    with left:
        if task.rule == "spring_series":
            options["mass_kg"] = st.selectbox("Полная подвешенная масса, кг", attempt["frozen"]["masses_kg"],
                                             index=None, format_func=display_number, key=f"mass-{key}")
        else:
            options["mass_kg"] = st.number_input("Полная подвешенная масса, кг", min_value=0.0, value=None,
                                                 format="%.5f", key=f"mass-{key}")
    with right:
        facts["max_extension_m"] = st.number_input("Наибольшее полное удлинение в этом опыте, м", min_value=0.0,
                                                  value=None, format="%.4f", key=f"extension-{key}",
                                                  help="Отсчёт от длины незагруженной пружины. "
                                                       "Значение нужно для проверки пригодности записи.")
    facts["condition"] = st.text_input("Пружина и крепление", max_chars=160, key=f"condition-{key}",
                                     help="Записывайте одинаковое обозначение для той же пружины и крепления.")


def show_record(record, task, index):
    report = record["result"]
    if report.get("schema_version") != 1:
        st.error("У записи неизвестная версия отчёта. Измерения этой записи недоступны.")
        return
    source = record["facts"].get("provenance", "demo" if record["source"] == "synthetic" else "own")
    diagnostics = report.get("diagnostics", {})
    event = diagnostics.get({"fall": "fall_events", "bounce": "first_bounce", "coupled": "target_observation",
                             "incline": "target_observation", "atwood": "target_observation"}.get(task.model), {})
    status = STATUS_LABELS.get(event.get("status", report["status"]), "Отчёт обработки")
    primary_name = {"D07": "mu", "D08": "acceleration_m_s2"}.get(task.id, task.quantity) if (
        task.rule == "adjustment" and record["role"] == "preliminary") else task.quantity
    primary = report.get("quantities", {}).get(primary_name)
    summary = f"{display_number(primary['value'])} {UNIT_LABELS.get(primary['unit'], primary['unit'])}" if primary else status
    if record["facts"].get("surface"):
        summary += f" · {record['facts']['surface']}"
    if task.model == "spring" and record["options"].get("mass_kg") is not None:
        summary += f" · {display_number(record['options']['mass_kg'])} кг"
    with st.expander(f"Повтор {index} · {summary}"):
        label = f"{PROVENANCE_LABELS.get(source, 'Источник не указан')} · {record['name']}"
        if record.get("inherited"):
            label += " · из предыдущей попытки"
        st.caption(label)
        if task.rule == "adjustment":
            st.caption(f"{ADJUSTMENT_SETTINGS[task.id]} · {display_number(record['facts'].get('setting_value'))}")
            if task.id == "D10":
                st.caption(f"Температура жидкости · {display_number(record['facts'].get('temperature_c'))} °C")
        if not primary:
            reason = event.get("reason") or report.get("reason")
            if reason:
                st.warning(reason)
        quantities = report.get("quantities", {})
        main_names = ("drop_height_m", "first_bounce_height_m") if task.model == "bounce" else (primary_name,)
        for name in main_names:
            if name in quantities:
                render_quantity(name, quantities[name])
        if event.get("contact_reference") == "both_trajectory_turns":
            st.warning("Нуль высот оценён по поворотам траектории. Для полной оценки оставьте мяч в кадре до остановки.")
        if record.get("plot"):
            caption = "График обработки" if task.rule == "adjustment" else "Траектория и подгонка"
            st.image(record["plot"], caption=caption, width="stretch")
        if report.get("warnings"):
            for warning in report["warnings"]:
                st.caption(warning)
        st.markdown("**Сведения для преподавателя**")
        if primary and report.get("reason"):
            st.caption(report["reason"])
        time = report.get("time", {})
        tracking = report.get("tracking", {})
        st.write(f"Кадры с треком · {tracking.get('valid_frames', 0)} из {tracking.get('frames', 0)}")
        if time.get("fps"):
            st.write(f"Частота обработки · {display_number(time['fps'])} кадр/с")
        if time.get("start_frame") is not None and time.get("end_frame_exclusive") is not None:
            st.write(f"Кадры окна · {time['start_frame']}–{time['end_frame_exclusive'] - 1}")
        cycles = diagnostics.get("cycles_observed")
        if cycles is not None:
            st.write(f"Колебаний в окне · {display_number(cycles)}")
        for field, event_label in (("release_s", "Отпускание"), ("first_contact_s", "Первое касание"),
                                   ("apex_s", "Вершина первого отскока"), ("observation_s", "Событие по треку")):
            if event.get(field) is not None:
                st.write(f"{event_label} · {display_number(event[field])} с")
        if event.get("time_bracket_s"):
            lower, upper = event["time_bracket_s"]
            st.write(f"Интервал события по треку · {display_number(lower)}–{display_number(upper)} с шкалы записи")
        if diagnostics.get("candidate_contact_s") is not None:
            st.write(f"Оценка момента контакта · {display_number(diagnostics['candidate_contact_s'])} с")
        if diagnostics.get("diameter_to_vessel_width") is not None:
            st.write(f"Отношение диаметра к ширине · {display_number(diagnostics['diameter_to_vessel_width'])}")
        if diagnostics.get("reynolds_candidate") is not None and "reynolds" not in quantities:
            st.write(f"Проверочная оценка числа Рейнольдса · {display_number(diagnostics['reynolds_candidate'])}")
        media = diagnostics.get("media", {})
        if media.get("container_cfr") is False:
            st.warning("Временные метки кадров идут с переменным шагом.")
        if media.get("media_resized"):
            st.caption("Кадр уменьшен для анализа с сохранением частоты и числа кадров.")
        if media.get("media_note"):
            st.caption(media["media_note"])
        for name, quantity in quantities.items():
            if name not in main_names:
                render_quantity(name, quantity)
        for name in main_names:
            if name not in quantities:
                continue
            components = quantities[name].get("uncertainty_components", {})
            if components:
                st.table([{"Вклад": COMPONENT_LABELS.get(key, key), "Величина": display_number(value)}
                          for key, value in components.items()])
        if record.get("track"):
            st.download_button("Скачать координаты CSV", record["track"], file_name=f"{task.id}-{index}.csv",
                               mime="text/csv", key=f"track-{record['id']}")


def render_quantity(name, quantity):
    value = display_number(quantity["value"])
    unit = UNIT_LABELS.get(quantity["unit"], quantity["unit"])
    uncertainty = quantity.get("standard_uncertainty")
    if uncertainty is not None:
        value += f" ± {display_number(uncertainty)}"
    st.write(f"**{QUANTITY_LABELS.get(name, name)}** · {value} {unit}")
    if uncertainty is None:
        st.caption("Полная стандартная неопределённость пока не оценена.")
    else:
        st.caption("Указана стандартная неопределённость видеоанализа.")


def check_limits(task, attempt, *, before_control=False):
    settings = attempt["settings"]
    answer = attempt["frozen"] or {}
    missing = []
    tolerance = {"duration_series": ("tolerance_s", "допуск времени"),
                 "bounce_height_target": ("height_tolerance_m", "допуск высоты отскока"),
                 "spring_ratio": ("ratio_tolerance", "допуск отношения периодов"),
                 "adjustment": ("pilot_tolerance", "пробный допуск к цели")}.get(task.rule)
    if tolerance and settings.get(tolerance[0]) is None:
        missing.append(tolerance[1])
    if task.rule not in {"prediction_interval", "spring_series"}:
        if not settings.get("coverage_factor"):
            missing.append("коэффициент охвата")
        if not settings.get("coverage_basis"):
            missing.append("обоснование коэффициента охвата")
    if missing:
        if task.rule == "duration_series":
            st.info("Время падения можно измерить и сравнить с целью. Для ответа по допуску пока нужны "
                    + ", ".join(missing) + ". Эти значения согласуют с преподавателем до опыта.")
        elif task.rule == "adjustment" and task.target is None and settings.get("pilot_target") is None:
            st.caption("Можно начать с предварительных запусков. Для проверки по допуску согласуйте с преподавателем "
                       "скорость, допустимое отклонение и способ оценить точность.")
        else:
            st.info("Формальная самопроверка ограничена. В настройках пропущены "
                    + ", ".join(missing) + ". Можно получить измерения и обсудить результат. "
                    "Согласуйте значения заранее и укажите их при создании новой попытки из каталога.")
    missing_plan = []
    if answer:
        if task.rule == "surface_loss" and answer.get("min_loss_difference") is None:
            missing_plan.append("минимальная полезная разница долей потерь")
        if task.rule == "adjustment" and answer.get("condition_delta") is None:
            missing_plan.append("пробный допуск настройки установки")
        if (task.rule == "prediction_interval" and answer.get("prediction_kind") == "true"
                and answer.get("coverage_factor") is None):
            missing_plan.append("коэффициент охвата при проверке физической высоты")
    if missing_plan:
        st.info("Интервальная проверка ограничена. В зафиксированном расчёте отсутствует "
                + ", ".join(missing_plan) + ". Для полной проверки задайте это в расчёте новой попытки.")
    if before_control:
        st.caption("До съёмки проверьте, с какой частотой телефон записывает опыт. "
                   "Если замедление встроено в файл, при загрузке укажите фактическую частоту съёмки.")


def result_panel(store, attempt, task, outcome):
    if not any(record["role"] == "control" for record in attempt["records"]):
        return
    st.subheader("Самопроверка")
    details = outcome["details"]
    counts = details["control_series"]
    incomplete = any(count < task.min_control for count in counts.values())
    is_fall = task.rule == "duration_series"
    if is_fall:
        fall_summary(task, attempt, outcome, counts[None])
    else:
        check_limits(task, attempt)
    checked_ids = {item["id"] for item in details["records"]}
    unknown_time = sum(record["id"] in checked_ids and not record["facts"]["timing_verified"]
                       for record in attempt["records"])
    if unknown_time:
        message = (f"Контрольных записей без подтверждённой шкалы времени — {unknown_time}. "
                   "Их измерения доступны для обсуждения.")
        if not attempt["reflection"]:
            message += " Если частота стала известна, загрузите тот же файл с уточнённой частотой."
        st.warning(message)
    labels = (("quality", "Пригодность данных"), ("agreement", "Численное согласие"),
              ("goal", "Достижение цели опыта"), ("reasoning", "Обоснованность решения"))
    if not is_fall:
        for key, label in labels:
            with st.container(border=True):
                st.markdown(f"**{label}**")
                st.write(outcome[key])
    series_results(task, details.get("series_rows", []))
    for note in dict.fromkeys(details.get("model_notes", [])):
        st.caption(note)
    with st.expander("Основания проверки для преподавателя"):
        if is_fall:
            for key, label in labels:
                st.markdown(f"**{label}**")
                st.write(outcome[key])
        for item in details["records"]:
            if item["issues"]:
                st.markdown(f"**{item['name']}**")
                for issue in item["issues"]:
                    st.write(issue)
        names = {item["id"]: item["name"] for item in details["records"]}
        if details["measurements"] and task.rule == "surface_loss":
            st.table([{"Запись": names[item["record_id"]], "Доля потерь": display_number(item.get("loss_fraction")),
                       "Стандартная неопределённость": display_number(item.get("loss_standard_uncertainty"))}
                      for item in details["measurements"]])
        elif details["measurements"] and task.rule == "adjustment":
            unit = UNIT_LABELS[task.unit]
            setting_unit = ADJUSTMENT_SETTINGS[task.id].rsplit(", ", 1)[1]
            st.table([{"Запись": names[item["record_id"]], f"Наблюдение, {unit}": display_number(item["observation"]),
                       f"Отклонение от цели, {unit}": display_number(item["difference"]),
                       f"Отклонение настройки, {setting_unit}": display_number(item["setting_difference"]),
                       f"Расширенная неопределённость, {unit}": display_number(item["expanded_uncertainty"])}
                      for item in details["measurements"]])
        elif details["measurements"]:
            unit = UNIT_LABELS.get(task.unit, task.unit)
            st.table([{
                "Запись": names[item["record_id"]],
                f"Разность, {unit}": display_number(item.get("difference")),
                f"Стандартная неопределённость, {unit}": display_number(
                    item.get("standard_uncertainty", item.get("observation_uncertainty"))),
                f"Расширенная неопределённость, {unit}": display_number(
                    item.get("expanded_uncertainty", item.get("additional_comparison_width"))),
            } for item in details["measurements"]])
        if details.get("comparisons"):
            st.table([{"Покрытия": f"{pair['surface_a']} / {pair['surface_b']}",
                       "Разность долей": display_number(pair["difference"]),
                       "Полуширина интервала": display_number(pair["expanded_uncertainty"]),
                       "Вывод": pair["meaning"]} for pair in details["comparisons"]])
        if details.get("ratio_interval"):
            lower, upper = details["ratio_interval"]
            st.write(f"Интервал отношения периодов · {display_number(lower)}–{display_number(upper)}")
        if "series_budget" in details:
            budget_labels = {"repeat": "Повторяемость", "fit": "Подгонка", "fps_shared": "Общий вклад времени",
                             "window_and_model": "Окно и модель", "standard": "Объединённая стандартная"}
            st.table([{"Вклад": budget_labels.get(name, name), "Неопределённость, с": display_number(value)}
                      for name, value in details["series_budget"].items()])
    if attempt["reflection"]:
        st.subheader("Ваш вывод")
        st.write(attempt["reflection"]["analysis"])
        st.write(attempt["reflection"]["conclusion"])
        if st.button("Начать повторную попытку", type="primary"):
            try:
                child = store.retry(attempt["id"])
            except ValueError as exc:
                st.error(str(exc))
            else:
                navigate(attempt_id=child)
        return

    questions = {
        "duration_series": "Сравните длительность по повторам. Как измените высоту и что сможете проверить следующим опытом?",
        "prediction_interval": "Как могли повлиять высота сброса, вращение мяча, покрытие или разброс предварительных данных?",
        "period_series": "Сопоставьте секундомер и видео. Что произойдёт с периодом, если изменить длину?",
        "surface_loss": "Какая разница сохранялась между повторами? Чем различие покрытий отличается от разброса сбросов?",
        "bounce_height_target": "Сопоставьте высоту первого отскока с целью. Где применима ваша модель и что измените?",
        "spring_ratio": "Сопоставьте отношение периодов с проектным. Как повлияли рабочий диапазон и масса пружины?",
        "spring_series": "Что говорят наклон и остатки? Почему динамическая и статическая оценки могут различаться?",
    }
    st.subheader("Анализ и вывод")
    st.write(questions.get(task.rule, "Сопоставьте расчёт и измерения. Что поможет проверить причину расхождения?"))
    if incomplete and not is_fall:
        st.warning(f"Контрольная серия неполная. Пригодных записей · {control_counts(task, counts)}. "
                   "Для продолжения добавьте записи в разделе «Контрольные записи». "
                   "Если завершите сейчас, дополнять эту серию будет нельзя.")
    with st.form("reflection"):
        analysis = st.text_area("Что могло повлиять на результат и как это проверить", max_chars=8000)
        conclusion = st.text_area("Вывод и следующая проверка", max_chars=8000)
        st.caption("Сохранение вывода завершает попытку. Новые измерения можно провести в повторной попытке.")
        submit_label = "Завершить с неполной серией" if incomplete else "Сохранить вывод"
        if st.form_submit_button(submit_label, type="secondary" if incomplete else "primary"):
            try:
                store.reflect(attempt["id"], analysis, conclusion)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.rerun()


def fall_summary(task, attempt, outcome, usable):
    details = outcome["details"]
    measurements = details["measurements"]
    if any(record["source"] == "synthetic" for record in attempt["records"]):
        st.caption("В серии есть демонстрационные записи. По ним можно потренироваться читать результат.")
    st.write(f"Цель опыта — **{display_number(task.target, '.2f')} с**.")
    if measurements:
        names = {item["id"]: item["name"] for item in details["records"]}
        rows = []
        for item in measurements:
            value = f"{display_number(item['observation'], '.4f')} с"
            difference = item["difference"]
            milliseconds = abs(difference) * 1000
            if milliseconds >= 0.1:
                magnitude = display_number(milliseconds, ".1f").removesuffix(",0")
                direction = "дольше" if difference > 0 else "короче"
                comparison = f"на {magnitude} мс {direction} цели"
            elif difference:
                comparison = "отличается от цели менее чем на 0,1 мс"
            else:
                comparison = "совпадает с целью"
            rows.append({"Ролик": names[item["record_id"]], "Время падения": value, "Сравнение": comparison})
        if len(rows) == 1:
            st.write(f"По видео падение заняло **{rows[0]['Время падения']}** — {rows[0]['Сравнение']}.")
        else:
            st.table(rows)
    else:
        st.write("По этим записям пока не удалось измерить время падения. Проверьте, "
                 "видны ли отпускание и первое касание.")
    if "within_tolerance" in details:
        st.write(outcome["goal"])
    elif not attempt["settings"].get("tolerance_s"):
        st.caption("Сравнить время с целью можно. Допустимое отклонение для проверки ещё не задано.")
    else:
        st.caption("Для проверки допуска нужны пригодные повторы и оценка точности измерений. "
                   "Условия проверки можно посмотреть ниже.")
    remaining = task.min_control - usable
    progress = f"Пригодных дублей — {usable} из {task.min_control}."
    if remaining > 0 and not attempt["reflection"]:
        st.warning(f"{progress} Добавьте ещё {remaining} в разделе «Контрольные записи». "
                   "При завершении неполной серии добавить записи позже будет нельзя.")
    else:
        st.caption(progress)


def series_results(task, rows):
    if not rows:
        return
    if task.rule == "surface_loss":
        st.subheader("Сравнение покрытий")
        st.table([{"Покрытие": row["surface"], "Пригодных повторов": row["repeat_count"],
                   "Средняя доля потерь": display_number(row.get("mean_loss_fraction")),
                   "Стандартная неопределённость": display_number(row.get("standard_uncertainty"))}
                  for row in rows])
    if task.rule == "spring_ratio":
        st.subheader("Сравнение периодов")
        st.table([{"Серия": row["phase"], "Пригодных повторов": row["repeat_count"],
                   "Средний период, с": display_number(row["period_s"]),
                   "Стандартная неопределённость, с": display_number(row.get("standard_uncertainty"))}
                  for row in rows])
    if task.rule == "spring_series":
        import altair as alt

        st.subheader("Зависимость периода от массы")
        table = [{"Полная масса, кг": display_number(row["mass_kg"]),
                  "Пригодных повторов": row["repeat_count"],
                  "Период, с": display_number(row.get("period_s")),
                  "Квадрат периода, с²": display_number(row.get("period_sq_s2")),
                  "Стандартная неопределённость T², с²": display_number(row.get("period_sq_standard_uncertainty")),
                  "При нагрузке, м": display_number(row.get("static_position_m"))}
                 for row in rows]
        if any(row.get("static_return_m") is not None for row in rows):
            for entry, row in zip(table, rows):
                entry["При снятии нагрузки, м"] = display_number(row.get("static_return_m"))
        st.table(table)
        points = [row for row in rows if row.get("period_sq_s2") is not None]
        if points:
            axis = alt.Chart(alt.Data(values=points)).encode(x=alt.X("mass_kg:Q", title="Полная подвешенная масса, кг"))
            marks = axis.mark_circle(size=90, color="#136C59").encode(
                y=alt.Y("period_sq_s2:Q", title="Квадрат периода, с²"),
                tooltip=[alt.Tooltip("mass_kg:Q", title="Масса, кг"), alt.Tooltip("period_s:Q", title="Период, с")],
            )
            observations = marks
            if any(row.get("period_sq_standard_uncertainty") is not None for row in points):
                errors = axis.mark_errorbar(ticks=True).encode(
                    y=alt.Y("period_sq_s2:Q", title="Квадрат периода, с²"),
                    yError=alt.YError("period_sq_standard_uncertainty:Q"),
                )
                observations = errors + marks
            if any(row.get("fit_period_sq_s2") is not None for row in points):
                fit = axis.mark_line(color="#475F59").encode(y=alt.Y("fit_period_sq_s2:Q", title="Квадрат периода, с²"))
                observations = fit + observations
            st.altair_chart(observations, width="stretch")
            if any(row.get("residual_s2") is not None for row in points):
                residuals = axis.mark_circle(size=60, color="#136C59").encode(
                    y=alt.Y("residual_s2:Q", title="Остаток квадрата периода, с²"),
                )
                st.altair_chart(residuals, width="stretch")


def journal_panel(store, attempt):
    with st.expander("Журнал попытки"):
        st.caption(f"Редакция задачи {attempt['task_revision']} · редакция критериев {attempt['criterion_revision']}")
        events = [{"Событие": EVENT_LABELS.get(event["kind"], "Обновление попытки"),
                   "Время Минска": timestamp(event["at"])} for event in attempt["events"]]
        if events:
            st.table(events)
        if attempt["parent_id"] and st.button("Открыть исходную попытку"):
            navigate(attempt_id=attempt["parent_id"])
    with st.expander("Удалить данные попытки"):
        confirmed = st.checkbox("Удалить данные этой попытки и всех повторов, которые из неё начаты")
        if st.button("Удалить попытку", disabled=not confirmed):
            try:
                store.delete(attempt["id"])
            except ValueError as exc:
                st.error(str(exc))
            else:
                navigate(task_id=attempt["task_id"])


def attempt_progress(task, attempt, preliminary_count, counts):
    steps = []
    if task.min_preliminary:
        needs_pilot = task.rule == "adjustment" and task.target is None
        pilot_ready = not needs_pilot or attempt["settings"].get("pilot_target") is not None
        label = "Предварительные записи и пробная цель" if needs_pilot else "Предварительные записи"
        steps.append((label, bool(attempt["frozen"]) or
                      (preliminary_count >= task.min_preliminary and pilot_ready)))
    steps.append(("Расчёт", bool(attempt["frozen"])))
    if task.independent_check:
        steps.append(("Ручной замер", bool(attempt["verification"])))
    enough_controls = bool(counts) and all(count >= task.min_control for count in counts.values())
    steps.extend((("Контрольные записи", enough_controls), ("Самопроверка и вывод", bool(attempt["reflection"]))))
    finished = bool(attempt["reflection"])
    current = next((index for index, (_, done) in enumerate(steps) if not done), len(steps))
    statuses = []
    for index, (label, done) in enumerate(steps):
        if done:
            statuses.append(f"{label} ✓")
        elif not finished and index == current:
            statuses.append(f"{label} (сейчас)")
        elif finished:
            statuses.append(f"{label} (неполная серия)")
        else:
            statuses.append(label)
    st.caption(" → ".join(statuses))
    if finished:
        st.caption("Попытка завершена. При необходимости начните повторную попытку после вывода.")
    elif current + 1 < len(steps):
        st.caption(f"Далее · {steps[current + 1][0]}.")


def task_page(store, task, attempt):
    st.caption(f"Lab Tracking / {task.public_id or task.id}")
    if st.button("← К задачам", type="tertiary"):
        navigate()
    st.title(task.title)
    st.write(task.brief)
    with st.expander("Как подготовить опыт и съёмку"):
        if task.model in GUIDE:
            st.write(GUIDE[task.model])
        st.caption("Снимайте без людей в кадре. Выберите яркую метку на контрастном фоне, закрепите камеру и проверьте частоту съёмки.")
    if attempt is None:
        start_attempt(store, task)
        return
    st.caption(f"Попытка · {attempt['alias']}")
    with st.expander("Сохранить ссылку или код попытки", expanded=not attempt["records"] and not attempt["frozen"]):
        st.caption("Скопируйте адрес этой страницы или код ниже. По коду можно открыть попытку в каталоге. "
                   "Доступ к сохранённым данным получает тот, у кого есть ссылка или код.")
        st.code(attempt["id"], language=None)
    outcome = check(attempt)
    counts = outcome["details"].get("control_series", {})
    preliminary_count = len(usable_preliminary(task, attempt["records"])) if task.min_preliminary else 0
    attempt_progress(task, attempt, preliminary_count, counts)
    if not attempt["reflection"] and (task.rule != "duration_series" or not outcome["details"]["records"]):
        check_limits(task, attempt, before_control=True)
    hints_panel(store, attempt, task)
    if task.min_preliminary:
        upload_panel(store, attempt, task, "preliminary")
    if task.rule == "adjustment" and not pilot_target(store, task, attempt):
        journal_panel(store, attempt)
        return
    if not attempt["frozen"]:
        if task.rule == "prediction_interval" and preliminary_count < task.min_preliminary:
            st.info(f"Форма прогноза откроется, когда будет {task.min_preliminary} пригодных записей. "
                    "Снимайте один и тот же мяч на одном покрытии. Обе высоты отсчитывайте от центра "
                    "мяча, лежащего на покрытии.")
        else:
            freeze_form(store, attempt, task)
    else:
        show_frozen(task, attempt["frozen"], attempt["verification"])
        if task.independent_check and not attempt["verification"]:
            verify_pendulum(store, attempt)
        else:
            upload_panel(store, attempt, task, "control", counts=counts)
            result_panel(store, attempt, task, outcome)
    journal_panel(store, attempt)


def main():
    if st.query_params.get("mode") == "analysis":
        from src.assisted_ui import render_review

        if st.sidebar.button("Вернуться к каталогу", key="close-assisted-analysis"):
            navigate()
        render_review(picker=RULER_PICKER, ruler_measurement=ruler_measurement,
                      root=REVIEW_PATH, formats=VIDEO_FORMATS, limit=VIDEO_LIMIT)
        return
    attempt_id = st.query_params.get("attempt")
    task_id = st.query_params.get("task")
    task = TASKS.get(task_id)
    if task_id and task is None:
        task = next((item for item in TASKS.values() if item.public_id == task_id), None)
    if not attempt_id and (task is None or not task.available):
        catalog()
        return
    try:
        store = Store(DB_PATH)
        attempt = store.get(attempt_id) if attempt_id else None
        if attempt:
            task = attempt_task(attempt)
    except (ValueError, OSError) as exc:
        st.title("Lab Tracking")
        st.error(str(exc))
        if st.button("Вернуться к каталогу"):
            navigate()
        return
    task_page(store, task, attempt)


if __name__ == "__main__":
    main()
