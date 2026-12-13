"""Наблюдаемые контрольные события по трекам D06–D08."""
from collections.abc import Mapping
from math import hypot, isfinite, sqrt

import numpy as np
from scipy.signal import find_peaks, savgol_filter

from src.motion import frame_boundary, number, scale_terms, time_terms
from src.result import quantity

DISTANCE_TARGETS = {"incline": 0.50, "atwood": 0.40}


def _rest_window(
    frames, times, coordinates, release_frame, release_s, fps, pixel, release_unc_s,
):
    """Оценка устойчивого положения центра непосредственно перед отпусканием."""
    last_safe = release_s - (release_unc_s or 0)
    prelude = (frames < release_frame) & (times <= last_safe) & (times >= release_s - .30)
    if np.count_nonzero(prelude) < 4 or frames[prelude][-1] < frame_boundary(last_safe, fps) - 2:
        raise ValueError("Нужно видеть несколько кадров покоя непосредственно перед отпусканием.")
    pre_frames = frames[prelude]
    if np.any(np.diff(pre_frames) > 2):
        raise ValueError("Детекции перед отпусканием прерываются. Проверьте трек и кадр отпускания.")
    rest = coordinates[prelude]
    center = np.median(rest, axis=0)
    if np.any(np.ptp(rest, axis=0) > 3 * pixel):
        raise ValueError("Перед отмеченным отпусканием объект заметно перемещается.")
    scatter = 1.4826 * np.median(np.abs(rest - center), axis=0)
    return center, np.maximum(pixel / sqrt(12), scatter)


def _initial_motion(frames, times, travel, release, release_unc, noise, pixel, fps, details):
    """Отсеять явно разрешимый толчок по короткому участку сразу после отпускания."""
    tau = times - release
    separated = travel > max(2 * pixel, 3 * noise)
    moving = np.flatnonzero(separated[:-1] & separated[1:] & (np.diff(frames) == 1))
    if len(moving):
        details["motion_detectable_s"] = float(times[moving[0]])
    estimates = []
    for window in (max(.14, 5 / fps), max(.22, 8 / fps)):
        use = tau <= window
        # При неопределённом начале не подгоняем удалённый от него участок.
        if np.count_nonzero(use) < 5 or np.any(np.diff(frames[use]) > 2):
            continue
        x = tau[use] / window
        y = travel[use]
        design = np.column_stack((x, x**2))
        inverse = np.linalg.pinv(design)
        speed, curvature = inverse @ y
        residual = y - design @ (speed, curvature)
        scatter = max(pixel / sqrt(12), float(np.linalg.norm(residual)) / sqrt(len(y) - 2))
        timing_unc = 1 / fps if release_unc is None else release_unc
        u_speed = hypot(
            float(np.linalg.norm(inverse[0])) * scatter / window,
            float(inverse[0].sum()) * noise / window,
            2 * curvature / window**2 * timing_unc,
        )
        estimates.append((float(speed / window), u_speed))
    details["release_speed_estimates_m_s"] = [{"value": value, "known_uncertainty": unc}
                                             for value, unc in estimates]
    if len(estimates) < 2:
        details["release_speed_status"] = "insufficient_samples"
        return
    (speed1, unc1), (speed2, unc2) = estimates
    if (speed1 * speed2 > 0 and abs(speed1) > 3 * unc1 and abs(speed2) > 3 * unc2
            and abs(speed1 - speed2) <= 3 * hypot(unc1, unc2)):
        details["release_speed_status"] = "resolved_nonzero"
        raise ValueError("Сразу после отпускания разрешается ненулевая начальная скорость. "
                         "Проверьте отметку отпускания и повторите опыт без толчка.")
    details["release_speed_status"] = "not_resolved"


def _distance_time(track, summary, model, release, release_unc, details):
    calibration = summary.get("calibration")
    axes = ("s_m", "lateral_m") if model == "incline" else ("y_m", "x_m")
    if not calibration or any(axis not in track for axis in axes):
        raise ValueError("Для времени прохождения расстояния нужен калиброванный трек.")
    fps = summary["fps"]
    pixel = calibration["scale_m_per_px"]
    distance = DISTANCE_TARGETS[model]
    if distance / pixel < 10:
        raise ValueError("Заданное расстояние занимает менее 10 пикселей. Снимите установку крупнее.")
    relative_terms = calibration.get("scale_relative_terms", calibration.get("relative_components", {}))
    data = track.dropna(subset=list(axes))
    frames, times = data.frame.to_numpy(int), data.t.to_numpy(float)
    positions = data[list(axes)].to_numpy(float)
    start = frame_boundary(release, fps)
    center, noise = _rest_window(frames, times, positions, start, release, fps, pixel, release_unc)
    travel = positions[:, 0] - center[0]
    track["observed_travel_m"] = track[axes[0]] - center[0]
    track["target_distance_m"] = distance
    summary.setdefault("plot", []).append(
        ("observed_travel_m", "target_distance_m", "Перемещение от точки покоя, м", "Целевое расстояние"),
    )
    details.update(distance_m=distance, axis="down_slope" if model == "incline" else "up",
                   rest_position_m=float(center[0]))
    first = int(np.searchsorted(frames, start))
    if first == len(frames) or frames[first] > start + 1:
        raise ValueError("Пропущены детекции в момент отпускания.")
    # Крупный скачок уже на первом кадре несовместим с размеченным стартом из покоя.
    if abs(travel[first]) > max(4 * pixel, .05 * distance):
        raise ValueError("К первому кадру после отпускания объект уже заметно сместился.")
    _initial_motion(frames[first:], times[first:], travel[first:], release, release_unc,
                    noise[0], pixel, fps, details)
    if details["release_speed_status"] == "insufficient_samples":
        summary.setdefault("warnings", []).append(
            "Для оценки начальной скорости мало детекций. Подтвердите отпускание без толчка по видео.",
        )
    crossings = np.flatnonzero(travel[first:] >= distance)
    if not len(crossings):
        raise ValueError(f"В кадре не наблюдается прохождение {distance:g} м в требуемом направлении.")
    right = first + int(crossings[0])
    left = right - 1
    if left < first or frames[right] != frames[left] + 1:
        raise ValueError("В районе первого пересечения метки нет двух соседних кадров с детекциями.")
    confirmation = np.arange(right, min(right + 3, len(travel)))
    if (len(confirmation) < 3 or np.any(np.diff(frames[confirmation]) != 1)
            or np.any(travel[confirmation] < distance - noise[0])):
        raise ValueError("Пересечение должно подтверждаться в следующих двух кадрах.")
    if np.any(np.diff(frames[first:right + 1]) > max(2, int(.10 * fps))):
        raise ValueError("В движении до метки есть длинный пропуск детекций.")
    path = travel[first:right + 1]
    if np.max(np.maximum.accumulate(path) - path) > max(3 * pixel, .04 * distance):
        raise ValueError("До метки наблюдается движение в обратном направлении или скачок трека.")
    lateral = positions[first:right + 1, 1]
    if np.ptp(lateral) > max(4 * pixel, .05 * distance):
        raise ValueError("Трек заметно отклоняется от оси шкалы.")
    step = travel[right] - travel[left]
    previous = np.diff(travel[max(first, left - 3):right])
    if len(previous) and step > 3 * max(pixel, float(np.max(previous))) and step > .10 * distance:
        raise ValueError("Скачок трека при пересечении метки не даёт надёжной отметки времени.")
    dt = times[right] - times[left]
    speed = step / dt
    observed = times[left] + (distance - travel[left]) / speed
    elapsed = float(observed - release)
    details.update(observation_s=float(observed), frame_bracket=frames[[left, right]].tolist(),
                   time_bracket_s=times[[left, right]].tolist(),
                   position_bracket_m=travel[[left, right]].tolist())
    return "time_to_distance_s", elapsed, {
        "release_mark": release_unc,
        "crossing_sampling": dt / sqrt(12),
        "tracking": hypot(noise[0], pixel / sqrt(12)) / speed,
        **scale_terms(distance / speed, relative_terms),
        **time_terms(elapsed, summary.get("fps_rel_unc")),
    }


def _envelope_samples(frames, t, x, fps, noise_px):
    """Полуразмахи между последовательными противоположными экстремумами."""
    # Короткое сглаживание уменьшает влияние дискретизации центроида на поиск поворотов.
    # Отсчёты полуразмаха берём по наблюдаемым координатам у найденных поворотов.
    grid = np.arange(frames[0], frames[-1] + 1)
    interpolated = np.interp(grid, frames, x)
    window = max(5, 2 * round(.05 * fps) + 1)
    if len(grid) < window:
        raise ValueError("Участок движения второго груза слишком короткий.")
    trace = savgol_filter(interpolated, window, 2)
    noise = max(1.5, 4 * noise_px)
    upper = find_peaks(trace, prominence=noise)[0]
    lower = find_peaks(-trace, prominence=noise)[0]
    turns = np.sort(np.concatenate((upper, lower)))
    turns = turns[np.isin(grid[turns], frames)]
    if len(turns) < 8:
        raise ValueError("Нужно больше различимых колебаний второго груза по обе стороны максимума.")
    observed = np.searchsorted(frames, grid[turns])
    measured = x[observed]
    alternating = (np.sign(measured[:-1]) * np.sign(measured[1:]) == -1)
    periods = np.diff(t[observed])
    typical = float(np.median(periods[alternating])) if np.any(alternating) else 0.
    adjacent = alternating & (periods >= .55 * typical) & (periods <= 1.45 * typical)
    left, right = observed[:-1][adjacent], observed[1:][adjacent]
    return left, right, (t[left] + t[right]) / 2, np.abs(x[right] - x[left]) / 2, typical


def _envelope_peak(track, summary, release, release_unc, details):
    fps = summary["fps"]
    if "pair_valid" not in track:
        raise ValueError("Для огибающей нужны треки двух различимых грузов.")
    paired = track.loc[track.pair_valid]
    frames, times = paired.frame.to_numpy(int), paired.t.to_numpy(float)
    positions = paired[["x_px_1", "x_px_2"]].to_numpy(float)
    start = frame_boundary(release, fps)
    center, noise = _rest_window(frames, times, positions, start, release, fps, 1., release_unc)
    origin = int(np.searchsorted(frames, start))
    if origin == len(frames) or frames[origin] > start + 1:
        raise ValueError("Пропущены детекции грузов в момент отпускания.")
    # Существенный пропуск до вершины не позволяет назвать её первой.
    gaps = np.flatnonzero(np.diff(frames[origin:]) > 2)
    stop = origin + int(gaps[0]) + 1 if len(gaps) else len(frames)
    window = slice(origin, stop)
    frames, times = frames[window], times[window]
    displacement = positions[window] - center
    left, right, sample_time, amplitude, half_period = _envelope_samples(
        frames, times, displacement[:, 1], fps, noise[1],
    )
    if len(amplitude) < 7:
        raise ValueError("Не удалось получить ряд последовательных полуразмахов второго груза.")
    smoothed = amplitude.copy()
    smoothed[1:-1] = (amplitude[:-2] + 2 * amplitude[1:-1] + amplitude[2:]) / 4
    min_prominence = max(2., 4 * noise[1])
    peaks, properties = find_peaks(smoothed, prominence=min_prominence)
    # Различимый максимум имеет растущую и спадающую части.
    # Два соседних полуразмаха на каждом плече защищают от единичного выброса.
    candidates = peaks[(peaks >= 2) & (peaks < len(amplitude) - 2)
                       & (properties["prominences"] >= .08 * smoothed[peaks])]
    middle_frames = ((frames[left] + frames[right]) // 2).astype(int)
    track["envelope_sample_px"] = track.frame.map(dict(zip(middle_frames, amplitude)))
    track["envelope_smooth_px"] = track.frame.map(dict(zip(middle_frames, smoothed)))
    summary.setdefault("plot", []).append(
        ("envelope_sample_px", "envelope_smooth_px", "Полуразмах второго груза, пикс.", "Сглаженные полуразмахи"),
    )
    if not len(candidates):
        suffix = " Трек прерывается до подтверждённой вершины." if len(gaps) else ""
        raise ValueError("Не удалось подтвердить рост и спад первого выраженного максимума огибающей." + suffix)
    peak = int(candidates[0])
    neighbourhood = slice(peak - 2, peak + 3)
    peak_times = sample_time[neighbourhood]
    if (np.max(np.diff(peak_times)) > 1.5 * half_period
            or sample_time[peak] - release < 4 * half_period
            or sample_time[0] - release > 3 * half_period
            or smoothed[0] > .65 * smoothed[peak]
            or np.ptp(displacement[times <= sample_time[1], 0]) < max(3., 4 * noise[0])):
        raise ValueError("Не подтверждён начальный перенос амплитуды от первого груза ко второму.")
    # У пологой вершины разброс центроидов допускает большее смещение времени,
    # чем один шаг полуразмахов. Охватываем соседние отсчёты на уровне шума.
    threshold = smoothed[peak] - max(.5, 2 * noise[1])
    lower = np.flatnonzero(smoothed[:peak] < threshold)
    upper = np.flatnonzero(smoothed[peak + 1:] < threshold)
    if not len(lower) or not len(upper):
        raise ValueError("У вершины огибающей не различаются оба края в пределах шума.")
    lower_t = float(sample_time[lower[-1]])
    upper_t = float(sample_time[peak + 1 + upper[0]])
    # Местная интерполяция соседних полуразмахов не использует частоты нормальных мод.
    offset = peak_times - sample_time[peak]
    curve = np.polyfit(offset, smoothed[neighbourhood], 2)
    vertex = -curve[1] / (2 * curve[0]) if curve[0] < 0 else 0.
    observed = float(np.clip(sample_time[peak] + vertex,
                             max(lower_t, peak_times[0]), min(upper_t, peak_times[-1])))
    elapsed = observed - release
    sample_unc = (upper_t - lower_t) / sqrt(12)
    details.update(observation_s=observed, time_bracket_s=[lower_t, upper_t],
                   interpolation_bracket_s=peak_times[[0, -1]].tolist(),
                   half_period_observed_s=half_period, envelope_peak_px=float(smoothed[peak]),
                   method="observed_half_swings")
    return "envelope_peak_time_s", elapsed, {
        "release_mark": release_unc, "envelope_sampling": sample_unc,
        **time_terms(elapsed, summary.get("fps_rel_unc")),
    }


def add_target_observation(model, track, summary, observation):
    """Дополнить отчёт измерением события независимо от статуса модельной подгонки."""
    if model not in {*DISTANCE_TARGETS, "coupled"}:
        raise ValueError("Наблюдаемое контрольное событие не предусмотрено для этой модели.")
    details = summary.setdefault("diagnostics", {}).setdefault("target_observation", {})
    details.update(status="unusable", reason="")
    try:
        if not isinstance(observation, Mapping) or set(observation) - {"release_s", "release_unc_s"}:
            raise ValueError("Укажите отметку отпускания и её неопределённость.")
        release = number("Отметка отпускания, с", observation.get("release_s"), optional=True)
        release_unc = number("Неопределённость отпускания, с", observation.get("release_unc_s"), optional=True)
        if release is None:
            details["status"] = "needs_measurement"
            raise ValueError("Отметьте момент отпускания по видео.")
        details.update(release_s=release, release_unc_s=release_unc)
        fps = summary.get("fps")
        if summary["status"] == "error" or track.empty or fps is None or not isfinite(fps) or fps <= 0:
            raise ValueError(summary.get("reason") or "Пригодный трек отсутствует.")
        if model == "coupled":
            key, elapsed, terms = _envelope_peak(track, summary, release, release_unc, details)
        else:
            details["method"] = "adjacent_frame_crossing"
            key, elapsed, terms = _distance_time(track, summary, model, release, release_unc, details)
        summary.setdefault("quantities", {})[key] = quantity(elapsed, "s", terms)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        details["reason"] = str(exc)
    else:
        details["status"] = "ok"
