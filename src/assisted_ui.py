"""Страница Streamlit для уточнения цели, области и наблюдаемых событий."""
from __future__ import annotations

from base64 import b64encode
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import streamlit as st

from src.assisted_fall import Target, analyze_assisted
from src.fall_video import analyze_video
from src.result import result_payload, write_json
from src.video_io import VideoReader

EVENT_NAMES = {
    "release": "Отпускание", "first_contact": "Первый контакт",
    "apex": "Вершина первого отскока", "second_contact": "Второй контакт",
}
MEASUREMENTS = {
    "fall_duration_s": "Время падения",
    "drop_height_m": "Высота сброса",
    "first_bounce_height_m": "Высота первого отскока",
}


def save_revision(directory, video_name, model, track, summary, *, fingerprint, source,
                  automatic, ruler, entered_fps):
    """Опубликовать трек и отчёт одной неизменяемой редакцией."""
    directory.mkdir(parents=True, exist_ok=True)
    name = "automatic" if automatic else "review-" + uuid4().hex[:12]
    published = directory / name
    with TemporaryDirectory(prefix=".staging-", dir=directory) as temporary:
        stage = Path(temporary) / "record"
        stage.mkdir()
        track.to_csv(stage / "track.csv", index=False)
        payload = result_payload(Path(video_name), model, source, summary, {"track": "track.csv"})
        payload["diagnostics"] = {**payload["diagnostics"], "provenance": {
            "video_sha256": fingerprint, "analysis": "automatic" if automatic else "assisted",
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "identity_verified": not automatic and summary["diagnostics"]["review"]["identity"]["status"]
            == "anchored_continuous",
            "original_analysis": None if automatic else "../automatic/result.json",
            "manual_measurements": {"ruler": ruler, "capture_fps": entered_fps},
        }}
        if automatic:
            payload["warnings"] = [*payload["warnings"], "Предварительный расчёт. Цель пользователем не подтверждена."]
        write_json(stage / "result.json", payload)
        stage.rename(published)
    return published


def download_history(directory):
    archive = BytesIO()
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as output:
        for folder in sorted(directory.iterdir()):
            if folder.name == "automatic" or folder.name.startswith("review-"):
                for file in ("result.json", "track.csv"):
                    output.write(folder / file, (folder / file).relative_to(directory))
    return archive.getvalue()


@st.cache_data(show_spinner=False, max_entries=24)
def preview_frames(contents, suffix, center):
    """Декодировать избранный кадр и его непосредственных соседей по номерам."""
    previews = []
    with TemporaryDirectory(prefix="lab-review-frame-") as directory:
        path = Path(directory) / ("video" + suffix)
        path.write_bytes(contents)
        with VideoReader(str(path)) as reader:
            for index, _, frame in reader.frames():
                if abs(index - center) <= 1:
                    height, width = frame.shape[:2]
                    factor = min(1.0, 960 / max(width, height))
                    resized = cv2.resize(frame, (round(width * factor), round(height * factor)),
                                         interpolation=cv2.INTER_AREA)
                    ok, data = cv2.imencode(".jpg", resized)
                    if not ok:
                        raise ValueError("Не удалось подготовить кадр для просмотра.")
                    previews.append((index, bytes(data), width, height))
                if index > center:
                    break
    return previews


def parse_windows(text):
    windows = {}
    for key, value in text.items():
        if value.strip():
            parts = value.replace("–", "-").split("-")
            if len(parts) != 2 or any(not part.strip().isdigit() for part in parts):
                raise ValueError(f"{EVENT_NAMES[key]}: введите два номера через дефис.")
            windows[key] = tuple(int(part) for part in parts)
    return windows


def run_video(contents, suffix, operation):
    with TemporaryDirectory(prefix="lab-review-video-") as directory:
        path = Path(directory) / ("video" + suffix)
        path.write_bytes(contents)
        return operation(path)


def show_trajectory(automatic, reviewed):
    axes = {"y_px": "Y вниз", "x_px": "X вправо"}
    axis = st.radio("Координата на графике", tuple(axes), horizontal=True,
                    format_func=axes.get, key="review-trajectory-axis")
    chart = automatic[["t", axis]].rename(columns={axis: "Автоматически"})
    if reviewed is not None and not reviewed.empty:
        chart = chart.merge(reviewed[["t", axis]].rename(columns={axis: "После уточнения"}),
                            on="t", how="outer")
    st.scatter_chart(chart, x="t", y=[c for c in chart if c != "t"],
                     x_label="Время съёмки, с", y_label=f"{axes[axis]}, px")


def show_revision(summary):
    review = summary["diagnostics"]["review"]
    if summary["status"] == "ok":
        st.success("Измерение выполнено по непрерывному треку отмеченной цели.")
    else:
        st.warning(summary["reason"])
    for key, result in summary["quantities"].items():
        if key in MEASUREMENTS:
            st.write(f"{MEASUREMENTS[key]} — **{result['value']:.5g} {result['unit']}**")
    if summary["quantities"] and any(q["standard_uncertainty"] is None for q in summary["quantities"].values()):
        st.caption("Бюджет неопределённости неполный.")
    for name, result in review["events"].items():
        left, right = result["frames"]
        status = "согласуется с треком" if result["status"] == "consistent" else result["reason"]
        st.write(f"{EVENT_NAMES[name]} · кадры {left}–{right} · {status}")
    if bracket := review.get("fall_duration_bracket_s"):
        st.write(f"Диапазон по выбранным кадрам · **{bracket[0]:.4f}–{bracket[1]:.4f} с**")


def render_review(*, picker, ruler_measurement, root, formats, limit):
    st.title("Анализ видео с уточнениями")
    st.caption("Свободное падение и первый отскок")
    allowed = ", ".join(ext.upper() for ext in formats)
    st.caption(f"{allowed}, до {limit // 1024**2} МиБ. Снимите короткий дубль неподвижной камерой. "
               "Покажите мяч в покое, отпускание и касание, а для отскока — также вершину и спуск.")
    st.write("После загрузки выберите измерение, постройте трек и отметьте на кадре мяч для уточнения.")
    upload = st.file_uploader("Видео опыта", type=formats, key="review-upload")
    if not upload:
        return
    if upload.size > limit:
        st.error(f"Выберите ролик размером до {limit // 1024**2} МиБ.")
        return
    contents = upload.getvalue()
    suffix = Path(upload.name).suffix.lower()
    fingerprint = sha256(contents).hexdigest()
    model = st.radio("Измерение", ("fall", "bounce"), horizontal=True,
                     format_func=lambda value: "Падение" if value == "fall" else "Первый отскок",
                     key="review-model")
    sources = {"recorded": "Видеозапись опыта", "synthetic": "Синтетическое видео"}
    source = st.selectbox("Происхождение видео", tuple(sources), format_func=sources.get, key="review-source")
    entered_fps = st.number_input("Частота съёмки, кадр/с", value=None, min_value=1.0,
                                  placeholder="Из файла", key="review-fps")
    ruler = ruler_measurement(upload, "review-ruler") if model == "bounce" else None
    settings = (fingerprint, model, source, entered_fps, ruler)
    record = st.session_state.get("review-record")
    if st.button("Построить автоматический трек", key="review-generate", type="primary"):
        try:
            track, summary = run_video(contents, suffix, lambda path: analyze_video(
                path, model=model, ruler=ruler, fps=entered_fps,
            ))
            directory = root / uuid4().hex
            save_revision(directory, upload.name, model, track, summary, fingerprint=fingerprint,
                          source=source, automatic=True, ruler=ruler, entered_fps=entered_fps)
            record = {"settings": settings, "track": track, "directory": directory, "reviewed": None}
            st.session_state["review-record"] = record
        except (ValueError, OSError) as exc:
            st.error(str(exc))
            return
    if record is None or record["settings"] != settings:
        return
    automatic = record["track"]
    if automatic.empty:
        st.warning("В записи нет кадров для анализа.")
        return
    st.subheader("Уточнение наблюдений")
    st.caption("Выберите кадр, где исследуемый мяч однозначно различим и ещё неподвижен. Отметьте его центр.")
    run_key = record["directory"].name
    center = st.number_input("Кадр для просмотра", min_value=int(automatic.frame.iloc[0]),
                             max_value=int(automatic.frame.iloc[-1]), step=1,
                             key=f"review-frame-{run_key}")
    try:
        previews = preview_frames(contents, suffix, center)
        _, jpeg, width, height = next(item for item in previews if item[0] == center)
    except (ValueError, OSError, StopIteration):
        st.error("Не удалось показать выбранный кадр.")
        return
    with st.expander("Область поиска"):
        cx, cy = st.columns(2)
        x0, x1 = cx.slider("Горизонтальные границы, %", 0, 100, (0, 100), key=f"review-roi-x-{run_key}")
        y0, y1 = cy.slider("Вертикальные границы, %", 0, 100, (0, 100), key=f"review-roi-y-{run_key}")
    roi = (x0 / 100, y0 / 100, x1 / 100, y1 / 100)
    anchor_key = f"review-anchor-{run_key}"
    epoch_key = f"review-anchor-epoch-{run_key}"
    target_key = f"review-target-{run_key}-{center}-{st.session_state.get(epoch_key, 0)}"
    if st.checkbox("Ввести центр цели вручную", key=f"review-keyboard-{run_key}"):
        st.image(jpeg, caption=f"Кадр {center} · {width} × {height} px")
        xcol, ycol = st.columns(2)
        x = xcol.number_input("X центра, px", min_value=0, max_value=width - 1, value=None, key=target_key + "-x")
        y = ycol.number_input("Y центра, px", min_value=0, max_value=height - 1, value=None, key=target_key + "-y")
        if x is not None and y is not None:
            st.session_state[anchor_key] = Target(center, x, y)
    else:
        previous = st.session_state.get(target_key)
        points = previous.get("points", []) if previous else []
        image = "data:image/jpeg;base64," + b64encode(jpeg).decode("ascii")
        picked = picker(key=target_key, data={"image": image, "points": points, "maximum": 1,
                                             "label": "Кадр для указания центра мяча", "roi": roi,
                                             "width": width, "height": height},
                        default={"points": []}, on_points_change=lambda: None)
        if picked.points:
            x, y = picked.points[0]
            st.session_state[anchor_key] = Target(center, round(x * (width - 1)), round(y * (height - 1)))
    target = st.session_state.get(anchor_key)
    if target:
        st.caption(f"Цель отмечена в кадре {target.frame} · ({target.x_px}, {target.y_px}) px")

        def clear_target():
            st.session_state.pop(anchor_key, None)
            st.session_state[epoch_key] = st.session_state.get(epoch_key, 0) + 1

        st.button("Очистить отметку цели", key=f"review-clear-{run_key}", on_click=clear_target)
    with st.expander("Соседние кадры"):
        for column, (frame, image, _, _) in zip(st.columns(len(previews)), previews):
            column.image(image, caption=f"Кадр {frame}")
    with st.form(key=f"review-edit-{run_key}"):
        with st.expander("Окна видимых событий"):
            st.caption("Для видимого события укажите кадры до и после него. При перекрытии оставьте поле пустым.")
            selected_events = EVENT_NAMES if model == "bounce" else ("release", "first_contact")
            text = {key: st.text_input(EVENT_NAMES[key], placeholder="например 38-39", key=f"{run_key}-{key}")
                    for key in selected_events}
        repeat = st.form_submit_button("Повторить анализ", disabled=target is None)
    if repeat:
        try:
            windows = parse_windows(text)
            reviewed, summary = run_video(contents, suffix, lambda path: analyze_assisted(
                path, model=model, target=target, roi=roi, event_windows=windows, ruler=ruler, fps=entered_fps,
            ))
            save_revision(record["directory"], upload.name, model, reviewed, summary, fingerprint=fingerprint,
                          source=source, automatic=False, ruler=ruler, entered_fps=entered_fps)
            record["reviewed"] = (reviewed, summary)
        except (ValueError, OSError) as exc:
            st.error(str(exc))
    st.subheader("Траектория")
    st.caption("Автоматический трек предназначен для просмотра. Цель в нём ещё не подтверждена.")
    latest = record["reviewed"]
    show_trajectory(automatic, latest[0] if latest else None)
    if latest:
        st.markdown("**Последний сохранённый пересчёт**")
        show_revision(latest[1])
    st.download_button("Скачать исходный анализ и уточнения", data=download_history(record["directory"]),
                       file_name="lab-tracking-analysis.zip", mime="application/zip", key="review-download")
