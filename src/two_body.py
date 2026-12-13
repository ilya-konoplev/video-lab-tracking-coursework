"""Центральное столкновение и нормальные моды связанных маятников."""
from __future__ import annotations

from dataclasses import asdict
from math import hypot, isfinite, pi

import numpy as np
import pandas as pd

from src.motion import (color, fit_line, frame_boundary, metric, number, period_uncertainty, read_tracks,
                        samples, scale_terms, time_terms)
from src.physics import fit_period
from src.result import quantity


_FIT_ERRORS = (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError)


def _paired_tracks(video, config1, config2, *, fps, start_s=0, end_s=None):
    tracks, summary = read_tracks(video, {1: color(config1), 2: color(config2, blue=True)},
                                  fps=fps, start_s=start_s, end_s=end_s)
    columns = ("x_px", "y_px", "radius_px", "confidence")
    pair = tracks[1][["frame", *columns]].merge(tracks[2][["frame", *columns]], on="frame",
                                                 how="outer", suffixes=("_1", "_2"), sort=True)
    pair.insert(1, "t", pair.frame.to_numpy(dtype=float) / summary["fps"])
    distance = np.hypot(pair.x_px_2 - pair.x_px_1, pair.y_px_2 - pair.y_px_1)
    # Две совпавшие детекции могут относиться к одной и той же цветовой метке.
    pair["pair_valid"] = np.isfinite(distance) & (distance >= 2)
    summary.update(frames=len(pair), valid_frames=int(pair.pair_valid.sum()), warnings=[])
    return pair, summary


def _window(name, bounds):
    if bounds is None:
        return None
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        raise ValueError(f"{name}: нужны две границы [начало, конец].")
    start, end = (number(name, boundary) for boundary in bounds)
    if end <= start:
        raise ValueError(f"{name}: конец должен следовать за началом.")
    return start, end


def _window_samples(track, start, end, fps, diagnostics, *, min_points=8, min_span_s=.15):
    valid = track.loc[track.pair_valid]
    frames = valid.frame.to_numpy(dtype=int)
    diagnostics.update(frames=len(track), valid_frames=len(valid),
                       coverage=len(valid) / len(track) if len(track) else None,
                       longest_gap_frames=int(np.diff(frames).max()) - 1 if len(frames) > 1 else None)
    if len(valid):
        first, last = map(float, valid.t.iloc[[0, -1]])
        stop = float(track.t.iloc[-1]) + 1 / fps if end is None else end
        diagnostics.update(first_valid_frame=int(frames[0]), last_valid_frame=int(frames[-1]),
                           observed_span_s=last - first, edge_gaps_s=[first - start, stop - last])
        edge_limit = max(3 / fps, .15 * (stop - start))
        if max(diagnostics["edge_gaps_s"]) > edge_limit:
            raise ValueError("У краёв окна недостаточно совместных детекций.")
    if end is not None and (not len(track) or frame_boundary(end, fps) > int(track.frame.iloc[-1]) + 1):
        raise ValueError("Видео не покрывает указанное окно.")
    paired = track.assign(pair_time=track.t.where(track.pair_valid))
    return samples(paired, ("pair_time",), min_points=min_points, min_span_s=min_span_s)


def _linear_motion(valid, diagnostics):
    fits = []
    for i in (1, 2):
        fit = fit_line(valid.t, valid[f"s{i}_px"])
        fits.append(fit)
        residual = valid[f"s{i}_px"].to_numpy() - fit.predict(valid.t.to_numpy())
        travel = abs(fit.velocity) * (valid.t.iloc[-1] - valid.t.iloc[0])
        diagnostics[f"ball{i}_fit_px"] = asdict(fit)
        diagnostics[f"ball{i}_max_residual_px"] = float(np.max(np.abs(residual)))
        if fit.rms > max(3., .035 * travel) or np.max(np.abs(residual)) > max(7., .09 * travel):
            raise ValueError(f"Координата шара {i} заметно отклоняется от прямой.")
    return fits


def _collision_geometry(before, after, before_fits, after_fits, gap, diagnostics):
    detected = pd.concat([before, after])
    radius_sum = float((detected.radius_px_1 + detected.radius_px_2).median())
    distance = (detected.s2_px - detected.s1_px).to_numpy()
    perpendicular = (detected.lateral2_px - detected.lateral1_px).to_numpy()
    lateral_ranges = [float(np.diff(np.percentile(detected[column], [5, 95]))[0])
                      for column in ("lateral1_px", "lateral2_px")]
    lateral_offset = float(np.quantile(np.abs(perpendicular), .9))
    diagnostics.update(marker_radius_sum_px=radius_sum, lateral_offset_p90_px=lateral_offset,
                       lateral_ranges_px=lateral_ranges)
    if max(lateral_offset, *lateral_ranges) > max(5., .30 * radius_sum):
        raise ValueError("Центры не движутся по общей прямой вдоль эталона.")

    order = 1 if np.median((before.s2_px - before.s1_px).to_numpy()) > 0 else -1
    signed_distance = order * distance
    if np.any(signed_distance <= max(2., .45 * radius_sum)):
        raise ValueError("Центры сблизились или поменялись местами внутри окон. Проверьте цветовые метки и окна.")
    diagnostics["initial_order"] = order

    # Ищем момент в зазоре, когда две пары прямых могут описывать одни и те же центры.
    middle = (gap[0] + gap[1]) / 2
    jumps = np.array([after_fit.predict(middle) - before_fit.predict(middle)
                      for before_fit, after_fit in zip(before_fits, after_fits)])
    velocity_jumps = np.array([after_fit.velocity - before_fit.velocity
                               for before_fit, after_fit in zip(before_fits, after_fits)])
    jump_norm = float(velocity_jumps @ velocity_jumps)
    shift = -float(jumps @ velocity_jumps) / jump_norm if jump_norm > 0 else 0.
    candidate = float(np.clip(middle + shift, *gap))
    jumps = jumps + (candidate - middle) * velocity_jumps
    spread = [hypot(b.rms, a.rms, (candidate - b.t_ref_s) * b.velocity_unc,
                    (candidate - a.t_ref_s) * a.velocity_unc)
              for b, a in zip(before_fits, after_fits)]
    distance_at_contact = order * (before_fits[1].predict(candidate) - before_fits[0].predict(candidate))
    diagnostics.update(candidate_contact_s=candidate, extrapolated_jumps_px=jumps.tolist(),
                       extrapolated_center_distance_px=float(distance_at_contact))
    if any(abs(jump) > max(6., .35 * radius_sum, 3 * sigma) for jump, sigma in zip(jumps, spread)):
        raise ValueError("Траектории до и после не стыкуются в зазоре. Проверьте, относятся ли окна к одному удару.")
    if not max(2., .45 * radius_sum) <= distance_at_contact <= max(15., 2 * radius_sum):
        raise ValueError("В зазоре центры по продолжению траекторий не сближаются до контакта.")
    return order


def analyze_collision(video, *, ruler=None, before_s=None, after_s=None, mass1_kg=None,
                      mass2_kg=None, mass1_unc_kg=None, mass2_unc_kg=None,
                      ball1_config=None, ball2_config=None, fps=None, fps_rel_unc=None):
    """Подогнать знаковые скорости двух шаров в раздельных окнах до и после удара."""
    before_s = _window("before_s", before_s)
    after_s = _window("after_s", after_s)
    if before_s is not None and after_s is not None and before_s[1] >= after_s[0]:
        raise ValueError("Между окнами до и после должен оставаться зазор с кадрами контакта.")
    masses = (number("mass1_kg", mass1_kg, optional=True, positive=True),
              number("mass2_kg", mass2_kg, optional=True, positive=True))
    mass_unc = (number("mass1_unc_kg", mass1_unc_kg, optional=True),
                number("mass2_unc_kg", mass2_unc_kg, optional=True))
    fps_rel_unc = number("fps_rel_unc", fps_rel_unc, optional=True)
    track, summary = _paired_tracks(video, ball1_config, ball2_config, fps=fps,
                                    start_s=before_s[0] if before_s else 0,
                                    end_s=after_s[1] if after_s else None)
    diagnostics = summary["diagnostics"]
    for label, bounds in (("before", before_s), ("after", after_s)):
        diagnostics[label] = {"window_s": bounds}
    diagnostics.update(masses_kg=masses, mass_unc_kg=mass_unc, assumptions=[
        "Окна относятся к одному удару. Цвета и массы сопоставлены при съёмке.",
        "В коэффициенте восстановления сокращаются общий пространственный масштаб и частота съёмки.",
        "Линейные подгонки оставляют ковариацию синхронных центров. Остатки разных кадров и окон считаются независимыми.",
        "Эталон и движение находятся в одной плоскости. Внешний импульс между окнами определяют по условиям опыта.",
    ])
    if ruler is None:
        summary.update(status="needs_measurement", reason="Задайте направленный мерный отрезок вдоль дорожки и его длину.")
        return track, summary
    _, scale, relative_scale = metric(track.rename(columns={"x_px_1": "x_px", "y_px_1": "y_px"}), ruler, summary)
    origin, tip = np.asarray(summary["calibration"]["ruler"]["points_px"], dtype=float)
    axis = (tip - origin) / np.linalg.norm(tip - origin)
    lateral = np.array([axis[1], -axis[0]])
    summary["calibration"]["axis_xy_up"] = [float(axis[0]), float(-axis[1])]
    summary["plot"] = []
    for i in (1, 2):
        points = track[[f"x_px_{i}", f"y_px_{i}"]].to_numpy(dtype=float) - origin
        track[f"s{i}_px"] = points @ axis
        track[f"lateral{i}_px"] = points @ lateral
        track[f"s{i}_m"] = track[f"s{i}_px"] * scale
        track[f"lateral{i}_m"] = track[f"lateral{i}_px"] * scale
        track[f"s{i}_fit_m"] = np.nan
        summary["plot"].append((f"s{i}_m", f"s{i}_fit_m", f"Координата шара {i} вдоль дорожки, м"))
    # Отдельные сырые детекции остаются в CSV и при окклюзии.
    radii = track.loc[track.pair_valid, ["radius_px_1", "radius_px_2"]].sum(axis=1)
    if len(radii):
        track["pair_valid"] &= np.hypot(track.s2_px - track.s1_px, track.lateral2_px - track.lateral1_px) >= .45 * radii.median()
    summary["valid_frames"] = int(track.pair_valid.sum())
    quantities = summary["quantities"]
    selected, fits = {}, {}
    failures = []
    for label, bounds, caption in (("before", before_s, "До удара"), ("after", after_s, "После удара")):
        if bounds is None:
            continue
        start, end = bounds
        fps_used = summary["fps"]
        window = track.loc[(track.frame >= frame_boundary(start, fps_used))
                           & (track.frame < frame_boundary(end, fps_used))]
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                valid = _window_samples(window, start, end, summary["fps"], diagnostics[label])
                window_fits = _linear_motion(valid, diagnostics[label])
                for i, fit in enumerate(window_fits, 1):
                    velocity = fit.velocity * scale
                    quantities[f"velocity{i}_{label}_m_s"] = quantity(velocity, "m/s", {
                        "fit": fit.velocity_unc * scale, **scale_terms(velocity, relative_scale),
                        **time_terms(velocity, fps_rel_unc),
                    })
                    fit_column = f"s{i}_fit_m"
                    track.loc[window.index, fit_column] = fit.predict(window.t.to_numpy()) * scale
                    track[f"s{i}_residual_m"] = track[f"s{i}_m"].where(track.pair_valid) - track[fit_column]
        except _FIT_ERRORS as exc:
            failures.append(f"{caption}. {exc}")
        else:
            selected[label], fits[label] = valid, window_fits
    if failures:
        summary.update(status="unusable", reason=" ".join(failures))
        return track, summary
    if before_s is None or after_s is None:
        summary.update(status="needs_measurement", reason="Укажите оба окна до и после удара, исключив контакт.")
        return track, summary

    before, after = selected["before"], selected["after"]
    missing = []
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            order = _collision_geometry(before, after, fits["before"], fits["after"],
                                        (before_s[1], after_s[0]), diagnostics)
            approach = fit_line(before.t, order * (before.s1_px - before.s2_px))
            separation = fit_line(after.t, order * (after.s2_px - after.s1_px))
            # Отсчитываем разрешение и по разбросу, и по ходу в пикселях за окно.
            closing_floor = max(3 * approach.velocity_unc, 2 / diagnostics["before"]["observed_span_s"])
            separating_floor = max(3 * separation.velocity_unc, 2 / diagnostics["after"]["observed_span_s"])
            c, b = approach.velocity, separation.velocity
            diagnostics.update(approach_m_s=c * scale, separation_m_s=b * scale,
                               approach_resolution_m_s=closing_floor * scale,
                               separation_resolution_m_s=separating_floor * scale)
            if c <= closing_floor:
                raise ValueError("До контакта шары не показывают различимого сближения.")
            e = b / c
            e_unc = hypot(separation.velocity_unc, abs(e) * approach.velocity_unc) / c
            resolution = hypot(separating_floor, abs(e) * closing_floor) / c
            if b < 0:
                diagnostics["restitution_candidate"] = quantity(e, "1", {"fit": e_unc})
                if b < -separating_floor:
                    raise ValueError("После контакта сохраняется различимое сближение. Проверьте выбор окон.")
                missing.append("Знак скорости разлёта не разрешён. Для коэффициента восстановления требуется уточнить скорости.")
            else:
                quantities["restitution"] = quantity(e, "1", {"fit": e_unc})
            if e > 1 + resolution:
                summary["warnings"].append("Коэффициент восстановления значимо больше 1. Проверьте установку и окна.")
            if None not in masses:
                _momentum(summary, before, after, fits, masses, mass_unc, scale, relative_scale, fps_rel_unc)
    except _FIT_ERRORS as exc:
        summary.update(status="unusable", reason=str(exc))
        return track, summary
    if None in masses:
        missing.append("Для импульсов укажите обе массы с привязкой к цветам.")
    if missing:
        summary.update(status="needs_measurement", reason=" ".join(missing))
    return track, summary


def _momentum(summary, before, after, fits, masses, mass_unc, scale, relative_scale, fps_rel_unc):
    quantities = summary["quantities"]
    before_v, after_v = (np.array([fit.velocity * scale for fit in fits[label]])
                         for label in ("before", "after"))
    # Подгонка линейной комбинации даёт СКО её скорости с учётом синхронных остатков.
    pre, post = (fit_line(valid.t, scale * (masses[0] * valid.s1_px + masses[1] * valid.s2_px))
                 for valid in (before, after))
    initial, final = pre.velocity, post.velocity
    change = final - initial

    def terms(value, fit_unc, mass_derivatives):
        return {"fit": fit_unc, **scale_terms(value, relative_scale), **time_terms(value, fps_rel_unc),
                **{f"mass{i}": None if unc is None else abs(derivative) * unc
                   for i, (derivative, unc) in enumerate(zip(mass_derivatives, mass_unc), 1)}}

    quantities["momentum_before_kg_m_s"] = quantity(initial, "kg·m/s", terms(initial, pre.velocity_unc, before_v))
    quantities["momentum_after_kg_m_s"] = quantity(final, "kg·m/s", terms(final, post.velocity_unc, after_v))
    change_terms = terms(change, hypot(pre.velocity_unc, post.velocity_unc), after_v - before_v)
    delta = quantity(change, "kg·m/s", change_terms)
    quantities["momentum_change_kg_m_s"] = delta
    quantities["momentum_change_abs_kg_m_s"] = quantity(abs(change), "kg·m/s", change_terms)
    x, y = summary["calibration"]["axis_xy_up"]
    diagnostics = summary["diagnostics"]
    diagnostics["momentum_vectors_xy_up_kg_m_s"] = {"before": [initial * x, initial * y], "after": [final * x, final * y]}
    u_delta = delta["standard_uncertainty"]
    if u_delta is None:
        state = "uncertainty_incomplete"
    else:
        state = "resolved_departure" if abs(change) > 3 * u_delta else "compatible_with_zero"
    diagnostics["momentum_comparison"] = {
        "status": state, "comparison_multiplier": 3,
        "exceeds_known_components": abs(change) > 3 * delta["known_uncertainty"],
        "condition": "Сопоставление с нулём по вкладам замеров. Интерпретация требует оценки внешнего импульса.",
    }
    u_before = quantities["momentum_before_kg_m_s"]["known_uncertainty"]
    denominator_floor = max(3 * u_before, 2 * scale * sum(masses) / diagnostics["before"]["observed_span_s"])
    diagnostics["relative_momentum_denominator_resolution_kg_m_s"] = denominator_floor
    if abs(initial) <= denominator_floor:
        diagnostics["relative_momentum_change_reason"] = "Начальный импульс неотличим от нуля по доступным данным."
        return
    ratio = final / initial
    relative_derivatives = (after_v - ratio * before_v) / abs(initial)
    fit_unc = hypot(post.velocity_unc, ratio * pre.velocity_unc) / abs(initial)
    # Для отношения общие масштаб и частота сокращаются, как и для e.
    quantities["relative_momentum_change"] = quantity(abs(change / initial), "1", {
        "fit": fit_unc, **{f"mass{i}": None if unc is None else abs(derivative) * unc
                           for i, (derivative, unc) in enumerate(zip(relative_derivatives, mass_unc), 1)},
    })


def _mode_fit(t, coordinate, diagnostics):
    fit = fit_period(t, coordinate)
    observed_span = float(t[-1] - t[0])
    cycles = observed_span / fit.period_s
    diagnostics.update(fit_px=asdict(fit), cycles_observed=cycles)
    if fit.amplitude < 2 or fit.amplitude < 2 * fit.rms:
        raise ValueError("Амплитуда мала или одиночная синусоида не описывает колебание.")
    step = np.diff(t)
    if np.median(step) * 5 >= fit.period_s or step.max() >= fit.period_s / 2:
        raise ValueError("Слишком редкие отсчёты или пропуск кадров для этой частоты.")
    if cycles < 4:
        raise ValueError("Нужно записать четыре полных цикла этой моды.")
    theta = 2 * pi * (t - fit.t_ref_s) / fit.period_s + fit.phase_rad
    cosine, sine = np.cos(theta), np.sin(theta)
    basis = np.column_stack((np.ones_like(t), cosine, sine))
    halves = t <= (t[0] + t[-1]) / 2
    amplitudes = [float(np.linalg.norm(np.linalg.lstsq(basis[mask], coordinate[mask], rcond=None)[0][1:]))
                  for mask in (halves, ~halves)]
    diagnostics["half_amplitudes_px"] = amplitudes
    if min(amplitudes) < max(amplitudes) / 2:
        raise ValueError("Амплитуда заметно меняется между половинами записи.")
    return fit, period_uncertainty(fit, t, coordinate)


def _mode_residual_response(fit, t, coordinate):
    # Последняя строка МНК даёт изменение частоты от единичной ошибки каждого отсчёта.
    tau = t - fit.t_ref_s
    theta = 2 * pi * tau / fit.period_s + fit.phase_rad
    cosine, sine = np.cos(theta), np.sin(theta)
    basis = np.column_stack((np.ones_like(tau), cosine, -fit.amplitude * sine,
                             -2 * pi * tau * fit.amplitude * sine))
    residual = coordinate - (fit.offset + fit.amplitude * cosine)
    return residual, np.linalg.pinv(basis)[-1]


def analyze_coupled(video, *, ball1_config=None, ball2_config=None, fps=None, fps_rel_unc=None,
                    start_s=0, end_s=None):
    """Оценить нормальные моды по сумме и разности синхронных координат грузов."""
    fps_rel_unc = number("fps_rel_unc", fps_rel_unc, optional=True)
    track, summary = _paired_tracks(video, ball1_config, ball2_config, fps=fps, start_s=start_s, end_s=end_s)
    diagnostics = summary["diagnostics"]
    diagnostics.update(coverage={}, modes={}, assumptions=[
        "Камера неподвижна. Грузы имеют равные массы, длины и масштаб проекции, малые углы и симметричное крепление связи.",
        "Обе моды используют одни кадры. Постоянные положения грузов учтены свободными коэффициентами.",
        "Ковариация подгонок учитывает синхронные остатки при независимости разных кадров.",
    ])
    in_col, anti_col = "q_in_px", "q_anti_px"
    track[in_col] = (track.x_px_1 + track.x_px_2).where(track.pair_valid) / 2
    track[anti_col] = (track.x_px_1 - track.x_px_2).where(track.pair_valid) / 2
    summary["plot"] = []
    for key, column, label in (("in", in_col, "Синфазная координата, пикс."),
                               ("anti", anti_col, "Противофазная координата, пикс.")):
        track[f"q_{key}_fit_px"] = np.nan
        summary["plot"].append((column, f"q_{key}_fit_px", label))
    try:
        valid = _window_samples(track, summary["start_s"], summary["end_s"], summary["fps"],
                                diagnostics["coverage"], min_points=20)
    except ValueError as exc:
        summary.update(status="unusable", reason=str(exc))
        return track, summary

    t = valid.t.to_numpy(dtype=float)
    mode_data, failures = {}, []
    quantities = summary["quantities"]
    # Формальная погрешность подгонки и часы оцениваются отдельно от свойств установки.
    unknown_terms = {"geometry": None, "motion_model": None}
    for key, column, label in (("in", in_col, "Синфазная мода"), ("anti", anti_col, "Противофазная мода")):
        mode_diagnostics = diagnostics["modes"][key] = {}
        values = valid[column].to_numpy(dtype=float)
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                fit, u_period = _mode_fit(t, values, mode_diagnostics)
                period = fit.period_s
                f = 1 / period
                u_f = None if u_period is None else u_period / period**2
                quantities[f"frequency_{key}_hz"] = quantity(f, "Hz", {"fit": u_f, **time_terms(f, fps_rel_unc), **unknown_terms})
                quantities[f"period_{key}_s"] = quantity(period, "s", {"fit": u_period, **time_terms(period, fps_rel_unc), **unknown_terms})
                fitted = track.loc[track.t.between(t[0], t[-1]), "t"]
                fit_column = f"q_{key}_fit_px"
                track.loc[fitted.index, fit_column] = fit.offset + fit.amplitude * np.cos(
                    2 * pi * (fitted - fit.t_ref_s) / period + fit.phase_rad)
                track[f"q_{key}_residual_px"] = track[column] - track[fit_column]
        except _FIT_ERRORS as exc:
            reason = str(exc)
            mode_diagnostics["reason"] = reason
            failures.append(f"{label}. {reason}")
        else:
            mode_data[key] = (f, u_f, fit, values)
    if failures:
        summary.update(status="needs_measurement" if mode_data else "unusable", reason=" ".join(failures))
        return track, summary

    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            _coupled_pair(summary, mode_data, t, fps_rel_unc, unknown_terms)
    except _FIT_ERRORS as exc:
        summary.update(status="unusable", reason=str(exc))
    return track, summary


def _coupled_pair(summary, modes, t, fps_rel_unc, unknown_terms):
    diagnostics = summary["diagnostics"]
    frequencies = np.array([modes[key][0] for key in ("in", "anti")])
    f_in, f_anti = frequencies
    delta = f_anti - f_in
    observation_limit = 1 / (t[-1] - t[0])
    diagnostics.update(frequency_split_hz=float(delta), record_resolution_hz=float(observation_limit))
    deviations = [modes[key][1] for key in ("in", "anti")]
    if any(u is None or not isfinite(u) for u in deviations):
        summary.update(status="needs_measurement", reason="Данные не определяют неопределённость разделения мод.")
        return
    residuals, responses = zip(*[_mode_residual_response(fit, t, values)
                                 for _, _, fit, values in modes.values()])
    residual_covariance = float(residuals[0] @ residuals[1] / (len(t) - 4))
    cross = float(residual_covariance * (responses[0] @ responses[1]))
    max_cov = deviations[0] * deviations[1]
    cross = float(np.clip(cross, -max_cov, max_cov))
    covariance = np.diag(np.square(deviations))
    covariance[0, 1] = covariance[1, 0] = cross
    diagnostics["frequency_fit_covariance_hz2"] = covariance.tolist()

    def propagated(derivatives):
        gradient = np.asarray(derivatives, dtype=float)
        return float(np.sqrt(max(0., float(gradient @ covariance @ gradient))))

    split_unc = propagated((-1., 1.))
    diagnostics["frequency_split_fit_unc_hz"] = split_unc
    resolution = max(observation_limit, 3 * split_unc)
    if delta < -resolution:
        summary.update(status="unusable", reason="Противофазная частота ниже синфазной. Проверьте общую геометрию и возбуждение мод.")
        return
    if delta <= resolution:
        summary.update(status="needs_measurement", reason="Разность частот не разрешена. Нужна запись как минимум одного полного биения.")
        return
    beat = 1 / delta
    sum_squared = frequencies @ frequencies
    coupling = (f_anti**2 - f_in**2) / sum_squared
    coupling_gradient = 4 * f_anti * f_in / sum_squared**2 * np.array([-f_anti, f_in])
    summary["quantities"].update(beat_period_s=quantity(beat, "s", {
        "fit": split_unc / delta**2, **time_terms(beat, fps_rel_unc), **unknown_terms,
    }), coupling=quantity(coupling, "1", {
        "fit": propagated(coupling_gradient), **unknown_terms,
    }))
