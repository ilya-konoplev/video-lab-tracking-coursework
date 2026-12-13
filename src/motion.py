"""Общие операции считывания, калибровки и оценки трека."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, hypot, isfinite, ulp
from numbers import Real

import numpy as np
import pandas as pd

from src.calibration import calibrate_ruler
from src.detector_color import ColorDetector
from src.tracking import track_objects
from src.video_io import VideoReader


def number(name: str, value, *, optional=False, positive=False) -> float | None:
    if optional and value is None:
        return None
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        result = float(value)
        if isfinite(result) and result >= 0 and (not positive or result > 0):
            return result
    sign = "положительное" if positive else "неотрицательное"
    raise ValueError(f"{name}: требуется конечное {sign} число.")


def color(config=None, *, blue=False) -> ColorDetector:
    if config is not None:
        return ColorDetector.from_config(config)
    if blue:
        return ColorDetector(hsv_lo=(95, 90, 60), hsv_hi=(135, 255, 255))
    return ColorDetector()


def frame_boundary(time_s: float, fps: float) -> int:
    """Индекс первого кадра около границы или после неё при округлении секунд."""
    frame = time_s * fps
    if not isfinite(frame):
        raise ValueError("Граница интервала выходит за численный диапазон.")
    return max(0, ceil(frame - 4 * ulp(frame)))


def read_tracks(video, detectors, *, fps=None, start_s=0, end_s=None) -> tuple[dict, dict]:
    """Декодировать исходные кадры один раз для всех детекторов."""
    fps = number("fps", fps, optional=True, positive=True)
    start_s = number("start_s", start_s)
    end_s = number("end_s", end_s, optional=True)
    if end_s is not None and end_s <= start_s:
        raise ValueError("Конец участка должен следовать за началом.")
    with VideoReader(str(video), fps_override=fps) as reader:
        info = reader.info
        if not isfinite(info.fps) or info.fps <= 0 or not isfinite(1 / info.fps):
            raise ValueError("Укажите фактическую частоту съёмки fps.")
        start_frame = frame_boundary(start_s, info.fps)
        stop_frame = None if end_s is None else frame_boundary(end_s, info.fps)
        decoded = 0
        reached_end = False

        def selected():
            nonlocal decoded, reached_end
            for index, timestamp, frame in reader.frames():
                decoded = index + 1
                if not isfinite(timestamp):
                    raise ValueError("Время кадра выходит за численный диапазон. Проверьте fps.")
                if stop_frame is not None and index >= stop_frame:
                    reached_end = True
                    break
                if index >= start_frame:
                    yield index, timestamp, frame

        tracks = track_objects(selected(), detectors)
    if decoded == 0:
        raise ValueError("Видео не содержит декодируемых кадров.")
    if not reached_end and decoded < info.n_frames:
        raise ValueError(f"Декодировано {decoded} из {info.n_frames} кадров. Проверьте видео.")
    first = next(iter(tracks.values()))
    detected = np.logical_and.reduce([table.x_px.notna().to_numpy() for table in tracks.values()])
    summary = {
        "status": "ok", "reason": "", "quantities": {}, "diagnostics": {},
        "frames": len(first), "valid_frames": int(detected.sum()),
        "fps": info.fps, "container_fps": info.container_fps if info.container_fps > 0 else None,
        "fps_source": "override" if fps is not None else "container",
        "start_s": start_s, "end_s": end_s,
        "start_frame": int(first.frame.iloc[0]) if len(first) else None,
        "end_frame_exclusive": int(first.frame.iloc[-1]) + 1 if len(first) else None,
        "frames_decoded": decoded,
        "width": info.width, "height": info.height,
    }
    if stop_frame is not None and stop_frame > decoded:
        summary.update(status="unusable", reason="Видео заканчивается до указанного конца участка.")
    return tracks, summary


def ruler_parameters(ruler) -> dict | None:
    if ruler is None:
        return None
    if not isinstance(ruler, dict):
        raise ValueError("ruler должен содержать точки отрезка и его длину.")
    points = ruler.get("points_px")
    if (not isinstance(points, (list, tuple)) or len(points) != 2 or
            any(not isinstance(point, (list, tuple)) or len(point) != 2 for point in points)):
        raise ValueError("ruler.points_px: нужны две пары [x, y].")
    return {
        "points_px": [[number("ruler.points_px", coordinate) for coordinate in point]
                      for point in points],
        "length_m": number("ruler.length_m", ruler.get("length_m"), positive=True),
        "length_unc_m": number("ruler.length_unc_m", ruler.get("length_unc_m"), optional=True),
        "click_unc_px": number("ruler.click_unc_px", ruler.get("click_unc_px"), optional=True),
    }


def metric(track: pd.DataFrame, ruler, summary: dict) -> tuple[pd.DataFrame, float, dict]:
    """Вернуть трек в метрах (X вправо, Y вверх) и составляющие масштаба."""
    params = ruler_parameters(ruler)
    if params is None:
        raise ValueError("Для метрического масштаба укажите ruler.")
    origin, tip = np.asarray(params["points_px"], dtype=float)
    if any(x >= summary["width"] or y >= summary["height"] for x, y in (origin, tip)):
        raise ValueError("Точки мерного отрезка должны находиться внутри кадра.")
    length = params["length_m"]
    u_length = params["length_unc_m"]
    u_click = params["click_unc_px"]
    with np.errstate(over="raise", invalid="raise"):
        result = calibrate_ruler(track, origin, tip, length, length_unc_m=u_length or 0,
                                 click_unc_px=u_click or 0)
    span_px = hypot(*(tip - origin))
    scale = result.scale_m_per_px
    terms = {"ruler_length": None if u_length is None else u_length / length,
             "ruler_clicks": None if u_click is None else np.sqrt(2) * u_click / span_px}
    if not isfinite(scale) or scale <= 0 or not isfinite(result.rel_uncertainty):
        raise ValueError("Масштаб или его неопределённость выходят за допустимый диапазон.")
    summary["calibration"] = {"mode": result.mode, "scale_m_per_px": scale,
                              "relative_components": terms, "ruler": params,
                              "notes": result.notes}
    return result.df, scale, terms


def samples(track: pd.DataFrame, columns, *, min_points=8, min_span_s=0.15,
            min_coverage=.6) -> pd.DataFrame:
    """Выбрать совместные отсчёты и проверить покрытие окна подгонки."""
    valid = track.dropna(subset=list(columns))
    if len(valid) < min_points or len(valid) < min_coverage * len(track):
        raise ValueError(f"Нужно от {min_points} детекций и от {min_coverage:.0%} покрытия окна.")
    t = valid.t.to_numpy(dtype=float)
    span = t[-1] - t[0]
    if span < min_span_s:
        raise ValueError(f"Детекции охватывают менее {min_span_s:g} с.")
    dt = np.diff(t)
    if np.any(dt <= 0) or not np.isfinite(t).all():
        raise ValueError("Временные отметки должны строго возрастать.")
    if np.max(dt) > span / 3:
        raise ValueError("Внутренний пропуск занимает более трети доступного интервала.")
    return valid


@dataclass
class LineFit:
    t_ref_s: float
    position: float
    velocity: float
    velocity_unc: float
    rms: float

    def predict(self, t):
        return self.position + self.velocity * (t - self.t_ref_s)


def fit_line(t, coordinate) -> LineFit:
    t = np.asarray(t, dtype=float)
    coordinate = np.asarray(coordinate, dtype=float)
    if (len(t) < 3 or t.shape != coordinate.shape or not np.isfinite(t).all()
            or not np.isfinite(coordinate).all() or np.any(np.diff(t) <= 0)):
        raise ValueError("Для линейной подгонки нужны три конечных отсчёта с возрастающим временем.")
    t_ref = float(t.mean())
    tau = t - t_ref
    position = float(coordinate.mean())
    ss = float(tau @ tau)
    velocity = float(tau @ (coordinate - position) / ss)
    residual = coordinate - (position + velocity * tau)
    sse = float(residual @ residual)
    return LineFit(t_ref, position, velocity, float(np.sqrt(sse / ((len(t) - 2) * ss))),
                   float(np.sqrt(sse / len(t))))


def scale_terms(value, scale_relative_terms, power=1) -> dict:
    return {name: None if rel is None else abs(value * power) * rel
            for name, rel in scale_relative_terms.items()}


def time_terms(value, fps_rel_unc, power=1) -> dict:
    return {"fps": None if fps_rel_unc is None else abs(value * power) * fps_rel_unc}


def fitted_acceleration(fit, t):
    tau = t - fit.t_ref_s
    return fit.position_m + fit.velocity_m_s * tau + fit.acceleration_m_s2 * tau**2 / 2


def period_uncertainty(fit, t, coordinate) -> float | None:
    """Условная ошибка периода из локальной линеаризации синусоидальной подгонки."""
    t = np.asarray(t, dtype=float) - fit.t_ref_s
    theta = 2 * np.pi * t / fit.period_s + fit.phase_rad
    sine, cosine = np.sin(theta), np.cos(theta)
    basis = np.column_stack((np.ones_like(t), cosine, -fit.amplitude * sine,
                             fit.amplitude * sine * 2 * np.pi * t / fit.period_s**2))
    if len(t) <= basis.shape[1] or np.linalg.matrix_rank(basis) != basis.shape[1]:
        return None
    residual = np.asarray(coordinate) - (fit.offset + fit.amplitude * cosine)
    sigma = np.sqrt((residual @ residual) / (len(t) - basis.shape[1]))
    return float(sigma * np.linalg.norm(np.linalg.pinv(basis)[-1]))
