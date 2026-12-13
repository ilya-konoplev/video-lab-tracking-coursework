"""Локальная загрузка, проверка времени и передача кадров в анализатор."""
from copy import deepcopy
from math import isfinite, ulp
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cv2

from src.experiments import analyze_experiment
from src.result import plot_tracks, result_payload
from src.video_io import VideoReader


MAX_UPLOAD_MIB = 100
MAX_SECONDS = 60
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}
COMMON_OPTIONS = {"fps", "fps_rel_unc", "start_s", "end_s"}
MODEL_OPTIONS = {
    "fall": {"ruler", "ball_preset"},
    "bounce": {"ruler", "ball_preset"},
    "pendulum": {"length_m", "length_unc_m", "bob_preset", "pivot_preset"},
    "spring": {"mass_kg", "mass_unc_kg", "spring_mass_kg", "spring_mass_unc_kg", "bob_preset"},
    "coupled": {"ball1_preset", "ball2_preset", "observation"},
    "incline": {"ruler", "block_preset", "angle_deg", "angle_unc_deg", "observation"},
    "atwood": {"ruler", "ball_preset", "mass1_kg", "mass2_kg", "pulley_equivalent_mass_kg", "observation"},
    "collision": {"ruler", "ball1_preset", "ball2_preset", "mass1_kg", "mass2_kg", "before_s", "after_s"},
    "stokes": {"ruler", "ball_preset", "diameter_m", "diameter_unc_m", "sphere_density_kg_m3",
               "fluid_density_kg_m3", "vessel_width_m"},
}
PRESETS = {
    "orange": {"hsv_lo": [4, 95, 65], "hsv_hi": [23, 255, 255]},
    "blue": {"hsv_lo": [95, 90, 60], "hsv_hi": [135, 255, 255]},
    "small_dark": {"hsv_lo": [0, 0, 0], "hsv_hi": [180, 255, 65],
                   "min_area": 4, "max_area": 600, "morph_ksize": 3},
    "pixel7": Path(__file__).resolve().parents[1] / "configs/hsv_pixel7_board_s75.json",
}
PRESET_FIELDS = ("ball", "bob", "pivot", "block", "ball1", "ball2")


def video_name(name, data):
    if not isinstance(name, str):
        raise ValueError("У файла должно быть имя.")
    name = Path(name.replace("\\", "/")).name
    if Path(name).suffix.lower() not in VIDEO_SUFFIXES or len(name) > 200:
        raise ValueError("Выберите видео MP4, MOV, M4V, AVI или MKV.")
    if not data:
        raise ValueError("Загруженный файл пуст.")
    if len(data) > MAX_UPLOAD_MIB * 1024**2:
        raise ValueError(f"Файл превышает {MAX_UPLOAD_MIB} МиБ. Сохраните более короткую запись.")
    return name


def preview_video(name, data):
    name = video_name(name, data)
    with TemporaryDirectory(prefix="lab-tracking-") as directory:
        path = Path(directory) / name
        path.write_bytes(data)
        with VideoReader(str(path)) as reader:
            ok, frame = reader.cap.read()
            if ok:
                return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    raise ValueError("В видео нет читаемых кадров.")


def video_timing(name, data):
    name = video_name(name, data)
    with TemporaryDirectory(prefix="lab-tracking-") as directory:
        path = Path(directory) / name
        path.write_bytes(data)
        with VideoReader(str(path)) as reader:
            return reader.info.container_fps, reader.info.n_frames


def regular_timestamps(path, fps, expected_frames):
    """Проверить контейнер на пропуски и переменный шаг, с учётом округления PTS."""
    if shutil.which("ffprobe") is None:
        return None
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "frame=best_effort_timestamp_time", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if output.returncode:
        return None
    try:
        times = [float(line.split(",", 1)[0]) for line in output.stdout.splitlines() if line.strip()]
    except ValueError:
        return None
    if len(times) != expected_frames or not all(isfinite(t) for t in times):
        return None
    tolerance = min(0.0011, 0.1 / fps)
    return all(abs(t - times[0] - i / fps) <= tolerance for i, t in enumerate(times))


def _prepared_video(original, options, diagnostics, *, preserve_resolution=False):
    with VideoReader(str(original)) as reader:
        info = reader.info
        if not isfinite(info.container_fps) or info.container_fps <= 0 or info.n_frames <= 0:
            raise ValueError("Не удалось прочитать частоту и число кадров видео.")
        if info.n_frames / info.container_fps > MAX_SECONDS + 4 * ulp(MAX_SECONDS):
            raise ValueError(f"Запись длиннее {MAX_SECONDS} с по шкале файла. Снимите более короткий ролик.")
        first = next(reader.frames(), None)
        if first is None:
            raise ValueError("В видео нет читаемых кадров.")
        height, width = first[2].shape[:2]
    cfr = regular_timestamps(original, info.container_fps, info.n_frames)
    diagnostics.update(container_cfr=cfr, original_frame_size=[width, height], media_resized=False)
    if preserve_resolution or min(width, height) <= 720 or cfr is not True:
        return original
    if shutil.which("ffmpeg") is None:
        diagnostics["media_note"] = "Для уменьшения кадра установите FFmpeg."
        return original
    output_dir = original.parent / "prepared"
    output_dir.mkdir()
    scaled = output_dir / "scaled.mp4"
    out_width = max(2, round(width * 360 / min(width, height)) * 2)
    out_height = max(2, round(height * 360 / min(width, height)) * 2)
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(original), "-map", "0:v:0",
               "-an", "-sn", "-vf", f"scale={out_width}:{out_height}", "-fps_mode", "passthrough",
               "-c:v", "libx264", "-preset", "fast", "-crf", "17", str(scaled)]
    encoded = subprocess.run(command, capture_output=True, timeout=90, check=False)
    if encoded.returncode:
        raise ValueError("Не удалось уменьшить кадр. Попробуйте снять короткий ролик MP4.")
    with VideoReader(str(scaled)) as reader:
        resized = reader.info
        first = next(reader.frames(), None)
    if (resized.n_frames != info.n_frames or abs(resized.container_fps - info.container_fps) > 1e-4 or
            first is None or first[2].shape[:2] != (out_height, out_width) or
            regular_timestamps(scaled, resized.container_fps, resized.n_frames) is not True):
        raise ValueError("После уменьшения изменились кадры или шкала времени. Используйте запись в 720p.")
    diagnostics.update(media_resized=True, analysis_frame_size=[out_width, out_height])
    ruler = options.get("ruler")
    if ruler:
        sx, sy = out_width / width, out_height / height
        ruler["points_px"] = [[(x + .5) * sx - .5, (y + .5) * sy - .5] for x, y in ruler["points_px"]]
        if ruler.get("click_unc_px") is not None:
            ruler["click_unc_px"] *= max(sx, sy)
    return scaled


def process_video(task, name, data, source, options):
    """Возвращает отчёт v1, график и CSV. Исходник существует только внутри вызова."""
    name = video_name(name, data)
    common = COMMON_OPTIONS - {"start_s", "end_s"} if task.model == "collision" else COMMON_OPTIONS
    permitted = common | MODEL_OPTIONS.get(task.model, set())
    if options.keys() - permitted:
        raise ValueError("Переданы неизвестные параметры обработки.")
    configured = deepcopy(options)
    for field in PRESET_FIELDS:
        preset = configured.pop(f"{field}_preset", None)
        if preset in (None, "default"):
            continue
        if preset not in PRESETS:
            raise ValueError("Выберите цвет метки из списка.")
        # ColorDetector читает конфиг из файла. Произвольные пути из формы закрыты.
        configured[f"{field}_config"] = PRESETS[preset]
    plot = track_csv = None
    diagnostics = {}
    with TemporaryDirectory(prefix="lab-tracking-") as directory:
        original = Path(directory) / name
        original.write_bytes(data)
        try:
            from src.motion import ruler_parameters

            for field in PRESET_FIELDS:
                key = f"{field}_config"
                if isinstance(configured.get(key), dict):
                    import json
                    config_path = original.parent / f"{field}.json"
                    config_path.write_text(json.dumps(configured[key]), encoding="utf-8")
                    configured[key] = config_path
            if "ruler" in configured:
                configured["ruler"] = ruler_parameters(configured["ruler"])
            media = _prepared_video(original, configured, diagnostics, preserve_resolution=task.model == "stokes")
            track, summary = analyze_experiment(media, task.model, **configured)
            if len(track):
                track_csv = track.to_csv(index=False).encode("utf-8")
            series = summary.get("plot")
            if not series and task.model == "incline" and "s_fit_m" in track and track.s_m.count():
                series = [("s_m", "s_fit_m", "Координата вдоль спуска, м")]
            if not series and task.model in ("fall", "bounce") and len(track) and track.y_px.count():
                track["unused_fit_px"] = float("nan")
                series = [("y_px", "unused_fit_px", "Вертикальная координата, пикс.")]
            if series:
                picture = original.parent / "trajectory.png"
                plot_tracks(picture, track, series)
                plot = picture.read_bytes()
        except (OSError, ValueError, TypeError, ArithmeticError, subprocess.SubprocessError, cv2.error) as error:
            reason = str(error).replace(str(original.parent) + "/", "")
            summary = {"status": "error", "reason": reason}
            plot = track_csv = None
        summary.setdefault("diagnostics", {})["media"] = diagnostics
        artifacts = {}
        if plot is not None:
            artifacts["plot"] = "trajectory.png"
        if track_csv is not None:
            artifacts["track"] = "track.csv"
        report = result_payload(original, task.model, source, summary, artifacts)
    return report, plot, track_csv
