"""Движение скользящего бруска по наклонной плоскости.

Рулетка задаёт масштаб и положительное направление вдоль спуска. Угол к
горизонту измеряется на установке независимо от направления в кадре.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from math import cos, hypot, isfinite, radians, tan
from numbers import Real
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.calibration import calibrate_ruler
from src.detector_color import ColorDetector
from src.motion import frame_boundary
from src.physics import fit_constant_acceleration
from src.tracking import COLUMNS, track_objects
from src.video_io import VideoReader


def _number(name: str, value, *, optional=False, positive=False) -> float | None:
    if optional and value is None:
        return None
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            number = float("inf")
        if isfinite(number) and number >= 0 and (not positive or number > 0):
            return number
    sign = "положительным" if positive else "неотрицательным"
    raise ValueError(f"{name} должно быть конечным {sign} числом.")


def _ruler_parameters(ruler) -> dict | None:
    if ruler is None:
        return None
    if not isinstance(ruler, dict):
        raise ValueError("ruler должен содержать точки отрезка и его длину.")
    points = ruler.get("points_px")
    if (not isinstance(points, (list, tuple)) or len(points) != 2 or
            any(not isinstance(point, (list, tuple)) or len(point) != 2 for point in points)):
        raise ValueError("ruler.points_px: нужны две пары [x, y] от верхней точки к нижней.")
    return {
        "points_px": [[_number("ruler.points_px", coordinate) for coordinate in point]
                      for point in points],
        "length_m": _number("ruler.length_m", ruler.get("length_m"), positive=True),
        "length_unc_m": _number("ruler.length_unc_m", ruler.get("length_unc_m"), optional=True),
        "click_unc_px": _number("ruler.click_unc_px", ruler.get("click_unc_px"), optional=True),
    }


def _track_window(reader: VideoReader, detector: ColorDetector, start_s: float,
                  end_s: float | None) -> tuple[pd.DataFrame, int, bool]:
    start_frame = frame_boundary(start_s, reader.fps)
    stop_frame = None if end_s is None else frame_boundary(end_s, reader.fps)
    frames_decoded = 0
    reached_end = False

    def selected_frames():
        nonlocal frames_decoded, reached_end
        for frame, time_s, image in reader.frames():
            frames_decoded = frame + 1
            if stop_frame is not None and frame >= stop_frame:
                reached_end = True
                break
            if frame >= start_frame:
                yield frame, time_s, image

    track = track_objects(selected_frames(), {"block": detector})["block"]
    return track, frames_decoded, reached_end


def _track_quality(track: pd.DataFrame, valid: pd.DataFrame, summary: dict) -> str | None:
    if track.empty:
        return "В выбранный интервал не попало кадров."
    if len(valid) < 12:
        return ("Нужно не менее 12 детекций бруска. Проверьте освещение, цветовую метку "
                "и настройки HSV.")
    if summary["valid_span_s"] < 0.5:
        return "Детекции бруска охватывают менее 0,5 с. Выберите более длинный участок спуска."
    if summary["tracking_coverage"] < 0.6:
        return "Брусок найден менее чем в 60 % кадров выбранного участка."
    if summary["longest_gap_s"] > summary["valid_span_s"] / 3:
        return "В треке есть пропуск длиннее трети интервала между первой и последней детекциями."

    # Для покоя сравниваем разброс вдоль обеих осей без крайних детекций. Проверка
    # движения именно вниз выполняется после задания направления по рулетке.
    coordinates = valid[["x_px", "y_px"]].to_numpy(dtype=float)
    lower, upper = np.quantile(coordinates, [0.1, 0.9], axis=0)
    if np.linalg.norm(upper - lower) < 5:
        return "Брусок почти неподвижен в кадре. Выберите участок скольжения."
    return None


def _apply_ruler(track: pd.DataFrame, ruler: dict, width: int,
                 height: int) -> tuple[pd.DataFrame, dict]:
    origin, tip = np.asarray(ruler["points_px"], dtype=float)
    if any(x >= width or y >= height for x, y in (origin, tip)):
        raise ValueError("Точки рулетки должны находиться внутри кадра.")
    length_unc_m = ruler["length_unc_m"]
    click_unc_px = ruler["click_unc_px"]
    with np.errstate(over="raise", invalid="raise"):
        calibration = calibrate_ruler(track, origin, tip, ruler["length_m"],
                                      length_unc_m=length_unc_m or 0, click_unc_px=click_unc_px or 0)
        displacement = tip - origin
        ruler_span_px = float(np.linalg.norm(displacement))
        axis = displacement / ruler_span_px
        across = np.array([-axis[1], axis[0]])
        offsets = track[["x_px", "y_px"]].to_numpy(dtype=float) - origin
        scale = calibration.scale_m_per_px
        if (scale <= 0 or not isfinite(scale * max(width, height)) or
                not isfinite(calibration.rel_uncertainty)):
            raise ValueError("Масштаб или его неопределённость выходят за допустимый диапазон.")
        track = calibration.df
        track["s_px"] = offsets @ axis
        track["lateral_px"] = offsets @ across
        track["s_m"] = track.s_px * scale
        track["lateral_m"] = track.lateral_px * scale

    scale_terms = {
        "ruler_length": None if length_unc_m is None else length_unc_m / ruler["length_m"],
        "ruler_clicks": None if click_unc_px is None else 2**0.5 * click_unc_px / ruler_span_px,
    }
    supplied = [value for value in scale_terms.values() if value is not None]
    scale_partial = calibration.rel_uncertainty if supplied else None
    return track, {
        "mode": calibration.mode,
        "ruler_span_px": ruler_span_px,
        "axis_px": axis.tolist(),
        "scale_m_per_px": scale,
        "scale_relative_terms": scale_terms,
        "scale_rel_uncertainty_partial": scale_partial,
        "scale_rel_uncertainty": scale_partial if len(supplied) == len(scale_terms) else None,
        "notes": calibration.notes,
    }


def _fit_positions(fit: dict, times: np.ndarray) -> np.ndarray:
    dt = times - fit["t_ref_s"]
    return fit["position_m"] + (fit["velocity_m_s"] + fit["acceleration_m_s2"] / 2 * dt) * dt


def _check_fit(valid: pd.DataFrame, fit: dict, scale: float) -> tuple[dict, str | None]:
    times = valid.t.to_numpy()
    start, stop = times[0], times[-1]
    acceleration = fit["acceleration_m_s2"]
    first_velocity, last_velocity = (
        fit["velocity_m_s"] + acceleration * (time - fit["t_ref_s"])
        for time in (start, stop)
    )
    displacement_px = float((last_velocity + first_velocity) / 2 * (stop - start) / scale)
    lateral_range_px = float(np.ptp(valid.lateral_px.to_numpy()))
    residual_px = (valid.s_m.to_numpy() - _fit_positions(fit, times)) / scale
    # Усреднение по четырём равным отрезкам времени отделяет систематическое
    # отклонение от покадрового шума. На пустом отрезке среднее не определено.
    boundaries = np.searchsorted(times, np.linspace(start, stop, 5)[1:-1])
    segments = np.split(residual_px, boundaries)
    systematic_residual_px = max(abs(float(segment.mean())) for segment in segments if len(segment))
    max_residual_px = float(np.max(np.abs(residual_px)))
    rms_px = fit["rms_m"] / scale
    diagnostics = {
        "initial_velocity_m_s": float(first_velocity),
        "final_velocity_m_s": float(last_velocity),
        "downslope_displacement_px": displacement_px,
        "lateral_range_px": lateral_range_px,
        "residual_rms_px": rms_px,
        "residual_max_px": max_residual_px,
        "residual_segment_mean_max_px": systematic_residual_px,
    }
    if not all(isfinite(value) for value in diagnostics.values()):
        return {}, "Подгонка вышла за численный диапазон. Проверьте масштаб и частоту съёмки."
    # Не различаем смену знака скорости в пределах примерно двух пикселей
    # за весь интервал. Это допускает отпускание бруска и конец перед остановкой.
    min_velocity = -2 * scale / (stop - start)
    if displacement_px < 8 or min(first_velocity, last_velocity) < min_velocity:
        return diagnostics, ("Участок должен содержать движение вниз по склону без разворота. "
                             "Проверьте порядок точек рулетки и границы скольжения.")
    if lateral_range_px > max(5, 0.04 * displacement_px):
        return diagnostics, ("Траектория заметно отклоняется поперёк эталонной оси. "
                             "Проверьте положение рулетки, ракурс и детекции.")
    if (rms_px > max(3, 0.02 * displacement_px) or
            max_residual_px > max(6, 0.05 * displacement_px) or
            systematic_residual_px > max(1.5, 0.01 * displacement_px)):
        return diagnostics, ("Координата заметно отклоняется от движения с постоянным ускорением. "
                             "Исключите толчок, остановку и неверные детекции.")
    return diagnostics, None


def _uncertainty(summary: dict, mu: float, denominator: float) -> dict:
    fit = summary["fit"]
    calibration = summary["calibration"]
    acceleration = abs(fit["acceleration_m_s2"])
    angle = radians(summary["angle_deg"])
    g = summary["g_m_s2"]
    angle_unc_deg = summary["angle_unc_deg"]
    fps_rel_unc = summary["fps_rel_unc"]
    g_unc_m_s2 = summary["g_unc_m_s2"]

    sensitivity_to_scale = acceleration / denominator
    scale_terms = calibration["scale_relative_terms"]
    length_rel_unc = scale_terms["ruler_length"]
    click_rel_unc = scale_terms["ruler_clicks"]
    contributions = {
        "fit": fit["acceleration_err_m_s2"] / denominator,
        "ruler_length": None if length_rel_unc is None else sensitivity_to_scale * length_rel_unc,
        "ruler_clicks": None if click_rel_unc is None else sensitivity_to_scale * click_rel_unc,
        "fps": None if fps_rel_unc is None else 2 * sensitivity_to_scale * fps_rel_unc,
        "angle": None if angle_unc_deg is None else abs(1 + mu * tan(angle)) * radians(angle_unc_deg),
        "g": None if g_unc_m_s2 is None else sensitivity_to_scale * (g_unc_m_s2 / g),
    }
    partial = hypot(*(term for term in contributions.values() if term is not None))
    missing = [source for source, term in contributions.items() if term is None]
    if not isfinite(partial):
        raise ValueError("Неопределённость μ выходит за численный диапазон. Проверьте замеры.")
    return {
        "contributions_to_mu": contributions,
        "scale_contribution_to_mu": (None if calibration["scale_rel_uncertainty"] is None
                                     else sensitivity_to_scale * calibration["scale_rel_uncertainty"]),
        "mu_unc_partial": partial,
        "mu_unc_combined": partial if not missing else None,
        "missing_sources": missing,
        "notes": [
            "Стандартные неопределённости объединены квадратично в линейном приближении "
            "для независимых входных величин.",
            "Частичная сумма учитывает только известные вклады.",
            "Перспектива, параллакс и отличие движения от модели в бюджет не входят. "
            "При параллельной траектории малая ошибка направления рулетки влияет на "
            "проекцию вдоль склона во втором порядке.",
        ],
    }


def analyze_video(video: Path, *, ruler=None, angle_deg=None, angle_unc_deg=None,
                  fps=None, fps_rel_unc=None, g_m_s2=9.81, g_unc_m_s2=None,
                  start_s=0, end_s=None, block_config=None) -> tuple[pd.DataFrame, dict]:
    """Определить знаковое ускорение и коэффициент трения скольжения."""
    ruler = _ruler_parameters(ruler)
    angle_deg = _number("angle_deg", angle_deg, optional=True, positive=True)
    angle_unc_deg = _number("angle_unc_deg", angle_unc_deg, optional=True)
    fps = _number("fps", fps, optional=True, positive=True)
    fps_rel_unc = _number("fps_rel_unc", fps_rel_unc, optional=True)
    g_m_s2 = _number("g_m_s2", g_m_s2, positive=True)
    g_unc_m_s2 = _number("g_unc_m_s2", g_unc_m_s2, optional=True)
    start_s = _number("start_s", start_s)
    end_s = _number("end_s", end_s, optional=True)
    if angle_deg is not None and angle_deg >= 90:
        raise ValueError("Угол наклона angle_deg должен быть между 0 и 90°.")
    if end_s is not None and end_s <= start_s:
        raise ValueError("Конец участка должен следовать за началом.")

    track = pd.DataFrame(columns=COLUMNS)
    summary = {
        "video": str(video),
        "model": "incline",
        "status": "ok",
        "reason": "",
        "fps": fps,
        "container_fps": None,
        "fps_source": "override" if fps is not None else "container",
        "fps_rel_unc": fps_rel_unc,
        "time_basis": "frame_index / fps (CFR)",
        "start_s": start_s,
        "end_s": end_s,
        "start_frame": None,
        "end_frame_exclusive": None,
        "frames": 0,
        "valid_frames": 0,
        "ruler": ruler,
        "angle_deg": angle_deg,
        "angle_unc_deg": angle_unc_deg,
        "g_m_s2": g_m_s2,
        "g_unc_m_s2": g_unc_m_s2,
        "calibration": None,
        "fit": None,
        "acceleration_m_s2": None,
        "mu": None,
        "uncertainty": None,
    }
    detector = ColorDetector() if block_config is None else ColorDetector.from_config(block_config)
    try:
        with VideoReader(str(video), fps_override=fps) as reader:
            info = reader.info
            if isfinite(info.container_fps) and info.container_fps > 0:
                summary["container_fps"] = info.container_fps
            if not isfinite(info.fps) or info.fps <= 0 or not isfinite(1 / info.fps):
                summary.update(status="error", reason="Не удалось определить частоту. Укажите частоту съёмки fps.")
                return track, summary
            summary["fps"] = info.fps
            track, frames_decoded, reached_end = _track_window(reader, detector, start_s, end_s)
    except (OSError, ValueError, OverflowError, cv2.error) as exc:
        summary.update(status="error", reason=f"Не удалось обработать видео. {exc}")
        return track, summary

    found = np.isfinite(track[["x_px", "y_px"]].to_numpy(dtype=float)).all(axis=1)
    valid = track.loc[found]
    width, height = info.width, info.height
    summary.update(
        frames=len(track), valid_frames=len(valid),
        tracking_coverage=len(valid) / len(track) if len(track) else None,
        frames_decoded=frames_decoded, container_frames=info.n_frames,
    )
    if len(track):
        summary.update(start_frame=int(track.frame.iloc[0]),
                       end_frame_exclusive=int(track.frame.iloc[-1]) + 1)
    if not np.isfinite(track.t.to_numpy(dtype=float)).all():
        summary.update(status="error", reason="Время кадров выходит за численный диапазон. Проверьте fps.")
        return track, summary
    if len(valid):
        first, last = int(valid.frame.iloc[0]), int(valid.frame.iloc[-1])
        longest_gap = int(np.diff(valid.frame).max()) - 1 if len(valid) > 1 else 0
        summary.update(first_valid_frame=first, last_valid_frame=last,
                       valid_span_s=(last - first) / info.fps, longest_gap_frames=longest_gap,
                       longest_gap_s=longest_gap / info.fps)
    if frames_decoded == 0:
        summary.update(status="error", reason="Не удалось декодировать ни одного кадра.")
        return track, summary
    if not reached_end and frames_decoded < info.n_frames:
        summary.update(status="unusable", reason="Декодирование завершилось раньше конца видео по метаданным.")
        return track, summary
    if end_s is not None and frame_boundary(end_s, info.fps) > frames_decoded:
        summary.update(status="unusable", reason="Видео заканчивается до указанного конца участка.")
        return track, summary

    reason = _track_quality(track, valid, summary)
    if reason is not None:
        summary.update(status="unusable", reason=reason)
        return track, summary
    if ruler is None:
        reason = "Отметьте две точки эталона вдоль спуска, от верхней к нижней, и укажите его длину."
        if angle_deg is None:
            reason += " Измерьте угол наклона установки к горизонту."
        summary.update(status="needs_measurement", reason=reason)
        return track, summary

    try:
        track, summary["calibration"] = _apply_ruler(track, ruler, width, height)
    except (ValueError, FloatingPointError) as exc:
        summary.update(status="error", reason=f"Проверьте калибровку по рулетке. {exc}")
        return track, summary
    valid = track.loc[found]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            fit = asdict(fit_constant_acceleration(valid.t.to_numpy(), valid.s_m.to_numpy()))
            scale = summary["calibration"]["scale_m_per_px"]
            diagnostics, reason = _check_fit(valid, fit, scale)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        summary.update(status="unusable", reason=f"Не удалось подогнать траекторию. {exc}")
        return track, summary
    if not all(isfinite(value) for value in fit.values()):
        summary.update(status="unusable", reason="Подгонка дала неконечные параметры. Проверьте масштаб и fps.")
        return track, summary

    summary.update(fit=fit, fit_diagnostics=diagnostics)
    fit_times = track.t.to_numpy(dtype=float)
    in_fit_span = track.frame.between(summary["first_valid_frame"], summary["last_valid_frame"])
    track.loc[in_fit_span, "s_fit_m"] = _fit_positions(fit, fit_times[in_fit_span])
    track["residual_m"] = track.s_m - track.s_fit_m
    if reason is not None:
        summary.update(status="unusable", reason=reason)
        return track, summary
    summary["acceleration_m_s2"] = fit["acceleration_m_s2"]
    if angle_deg is None:
        summary.update(status="needs_measurement", reason="Для расчёта μ измерьте угол наклона установки к горизонту.")
        return track, summary

    angle = radians(angle_deg)
    denominator = g_m_s2 * cos(angle)
    if denominator <= 0:
        summary.update(status="error", reason="g_m_s2 слишком мало для расчёта μ.")
        return track, summary
    mu = tan(angle) - fit["acceleration_m_s2"] / denominator
    if not isfinite(mu):
        summary.update(status="error", reason="Расчёт дал неконечное μ. Проверьте масштаб, угол и g.")
        return track, summary
    if mu < 0:
        summary.update(status="unusable", mu_candidate=mu,
                       reason="Расчёт дал отрицательное μ. Проверьте угол, масштаб, частоту и участок скольжения.")
        return track, summary
    try:
        summary["uncertainty"] = _uncertainty(summary, mu, denominator)
    except ValueError as exc:
        summary.update(status="error", reason=str(exc))
        return track, summary
    summary["mu"] = mu
    return track, summary


def _save_fit_plot(path: Path, track: pd.DataFrame) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(figure)
    coordinates, residuals = figure.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    coordinates.plot(track.t, track.s_m, ".", color="tab:blue", label="Детекции бруска")
    coordinates.plot(track.t, track.s_fit_m, color="tab:orange", label="Квадратичная подгонка")
    coordinates.set_title("Движение по наклонной плоскости")
    coordinates.set_ylabel("Координата вдоль спуска, м")
    coordinates.legend()
    residuals.plot(track.t, track.residual_m * 1000, ".", color="tab:blue")
    residuals.axhline(0, color="0.5", linewidth=1)
    residuals.set_ylabel("Остаток, мм")
    residuals.set_xlabel("Время съёмки, с")
    coordinates.grid(alpha=0.25)
    residuals.grid(alpha=0.25)
    figure.savefig(path, dpi=150)


def save_result(outdir: Path, track: pd.DataFrame, summary: dict) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    track.to_csv(outdir / "incline_track.csv", index=False)
    report_path = outdir / "incline.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    plot_path = outdir / "incline_fit.png"
    if summary["fit"] is None:
        plot_path.unlink(missing_ok=True)
    else:
        _save_fit_plot(plot_path, track)
    return report_path
