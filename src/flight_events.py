"""Автоматические измерения отпускания и первого отскока по вертикали кадра."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, hypot, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.signal import find_peaks

from src.motion import fitted_acceleration, scale_terms, time_terms
from src.physics import AccelerationFit, MIN_POINTS, fit_constant_acceleration
from src.result import quantity

_BASELINE_WINDOW_S = .08
_STATIONARY_WINDOW_S = .11
_DEPARTURE_FRACTION = .08


@dataclass(frozen=True)
class Contact:
    index: int
    approximate_s: float
    kind: str


@dataclass(frozen=True)
class RestingTail:
    level_px: float
    uncertainty_px: float
    first_within_tolerance: int | None
    confirmed_from: int


class EventRejection(ValueError):
    """Причина остановки с измеренными величинами для отчёта."""

    def __init__(self, code, reason, **evidence):
        super().__init__(reason)
        self.code = code
        self.evidence = evidence


def _rejection(error):
    return {
        "status": "unusable", "reason": str(error),
        "reason_code": error.code if isinstance(error, EventRejection) else "fit_error",
        "evidence": error.evidence if isinstance(error, EventRejection) else {},
    }


def _vertex(fit: AccelerationFit):
    time = fit.t_ref_s - fit.velocity_m_s / fit.acceleration_m_s2
    return time, float(fitted_acceleration(fit, time))


def _require_continuity(times, dt, code, reason, *, limit_frames=2.5):
    gaps = np.diff(times)
    if len(gaps) and np.max(gaps) > limit_frames * dt:
        index = int(np.argmax(gaps))
        raise EventRejection(code, reason, gap_start_s=float(times[index]),
                             gap_end_s=float(times[index + 1]), gap_s=float(gaps[index]),
                             limit_s=limit_frames * dt)


def _surface_observations(t, y, dt):
    """Выделить развороты и независимо проверить уровень покоя в конце записи."""
    if not len(y):
        raise EventRejection("contact_unseen", "В треке нет наблюдений мяча.")
    initial_y = np.median(y[:max(3, ceil(_BASELINE_WINDOW_S / dt))])
    depth = np.percentile(y, 95) - initial_y
    if depth < 16:
        raise EventRejection("vertical_displacement", "На видео недостаточно заметное вертикальное перемещение мяча.",
                             displacement_px=float(depth), minimum_px=16)
    near_surface = initial_y + .83 * depth
    peaks, _ = find_peaks(y, prominence=max(3, .025 * depth))
    contacts = [Contact(int(i), float(t[i]), "bounce") for i in peaks if y[i] >= near_surface]

    # При мягкой посадке движение вверх может отсутствовать. Последние кадры
    # подтверждают уровень центра лежащего (или катящегося) мяча.
    n = max(4, ceil(.09 / dt))
    if len(y) < n:
        return contacts, None
    tail = y[-n:]
    level = float(np.median(tail))
    tolerance = max(1.1, .003 * depth)
    if (level < near_surface or np.max(np.abs(tail - level)) > tolerance
            or np.any(np.diff(t[-n:]) > 1.5 * dt)):
        return contacts, None
    outside = np.flatnonzero(np.abs(y - level) > tolerance)
    first_near = int(outside[-1] + 1) if outside.size else None
    return contacts, RestingTail(level, max(.5, float(np.std(tail, ddof=1))),
                                 first_near, len(y) - n)


def _contact_candidates(t, turns, rest, dt):
    """Конец входящей ветви может подтверждаться разворотом или плато покоя."""
    contacts = turns.copy()
    if rest is not None and rest.first_within_tolerance is not None:
        i = rest.first_within_tolerance
        # Последний разворот непосредственно перед плато может быть
        # деформацией при том же контакте, а не новым отдельным ударом.
        if not contacts or t[i] - contacts[-1].approximate_s > 2.5 * dt:
            contacts.append(Contact(i, float(t[i]), "settling"))
    if not contacts:
        raise EventRejection("contact_unseen", "Не видно касания: запишите разворот мяча или несколько кадров после остановки.")
    return contacts


def _contact_bracket(t, dt, contact):
    i = contact.index
    if i == 0 or i == len(t) - 1 or max(t[i] - t[i - 1], t[i + 1] - t[i]) > 1.5 * dt:
        raise EventRejection("contact_gap", "Около касания пропущены кадры с мячом. Переснимите опыт без перекрытий.",
                             contact_s=contact.approximate_s,
                             gap_before_s=None if i == 0 else float(t[i] - t[i - 1]),
                             gap_after_s=None if i == len(t) - 1 else float(t[i + 1] - t[i]))
    return float(t[i - 1]), float(t[i + 1])


def _impact(t, dt, contact, fit, resting_level):
    """Уточнить приход в положение центра у поверхности, если виден покой."""
    lo, hi = _contact_bracket(t, dt, contact)
    observed = contact.approximate_s
    uses_resting_level = False
    if resting_level is not None:
        # У подлетающего мяча экранная координата растёт. Пересечение
        # ограничено соседними кадрами, чтобы избежать дальнего продолжения.
        def distance(time):
            return fitted_acceleration(fit, time) - resting_level

        if distance(lo) <= 0 <= distance(hi):
            observed = brentq(distance, lo, hi)
            uses_resting_level = True
            if contact.kind == "settling":
                # Вход в пространственный допуск может предшествовать
                # касанию. Выбираем пару наблюдений, окружающих корень.
                if observed <= contact.approximate_s:
                    hi = contact.approximate_s
                else:
                    lo = contact.approximate_s
        elif contact.kind == "settling":
            raise EventRejection("settling_unresolved", "Переход от падения к остановке мяча различить не удалось.",
                                 left_s=lo, right_s=hi, resting_center_px=resting_level)
    return observed, max(observed - lo, hi - observed) / sqrt(3), uses_resting_level


def _release(t, y, radius, dt, first, baseline_start=0):
    """Подтвердить баллистику и наблюдаемый покой перед вершиной параболы."""
    i = first.index
    baseline_count = max(3, ceil(_BASELINE_WINDOW_S / dt))
    baseline = np.median(y[baseline_start:baseline_start + baseline_count])
    displacement = max(16, y[i] - baseline)
    away_from_hand = y[:i] > baseline + _DEPARTURE_FRACTION * displacement
    before_contact = t[:i] < t[i] - max(.006, .45 * dt)
    selected = np.flatnonzero(away_from_hand & before_contact & (np.arange(i) >= baseline_start))
    if len(selected) < MIN_POINTS:
        raise EventRejection("fit_points", "До первого касания недостаточно кадров свободного падения.",
                             contact_s=first.approximate_s, selected_points=len(selected),
                             minimum_points=MIN_POINTS)
    _require_continuity(t[selected], dt, "fall_fit_gap", "Трек прерывается до первого касания.")
    fit = fit_constant_acceleration(t[selected], y[selected])
    rms_limit = max(1.5, .012 * displacement)
    if (fit.acceleration_m_s2 <= 3 * fit.acceleration_err_m_s2
            or fit.rms_m > rms_limit):
        raise EventRejection("fall_fit", "Траектория до касания расходится с моделью свободного падения.",
                             selected_points=len(selected), rms_px=fit.rms_m, rms_limit_px=float(rms_limit),
                             acceleration_px_s2=fit.acceleration_m_s2, acceleration_unc_px_s2=fit.acceleration_err_m_s2)
    release, top = _vertex(fit)
    if not t[baseline_start] + .07 <= release < t[selected[0]]:
        raise EventRejection("release_outside_window", "Начало падения должно быть видно. Снимите неподвижный мяч до отпускания.",
                             release_candidate_s=release, first_tracked_s=float(t[baseline_start]),
                             fit_start_s=float(t[selected[0]]))

    stationary = (t >= max(t[baseline_start], release - _STATIONARY_WINDOW_S)) & (t <= release)
    minimum_stationary = max(3, ceil(.055 / dt))
    if stationary.sum() < minimum_stationary:
        raise EventRejection("stationary_points", "На записи мало кадров с неподвижным мячом перед отпусканием.",
                             release_candidate_s=release, stationary_points=int(stationary.sum()),
                             minimum_points=minimum_stationary)
    tolerance = max(1.5, .008 * displacement, 2 * fit.rms_m)
    stationary_position = float(np.median(y[stationary]))
    stationary_span = float(np.max(np.abs(y[stationary] - stationary_position)))
    release_offset = abs(stationary_position - top)
    if stationary_span > tolerance or release_offset > 2 * tolerance:
        raise EventRejection("stationary_inconsistent",
                             "Перед падением мяч заметно смещался или его контур менялся. Удерживайте его неподвижно перед отпусканием.",
                             release_candidate_s=release, stationary_deviation_px=stationary_span,
                             vertex_offset_px=release_offset, stationary_limit_px=float(tolerance),
                             vertex_offset_limit_px=2 * float(tolerance))
    _require_continuity(t[(t >= release - .07) & (t <= t[i])], dt, "event_window_gap",
                        "На записи пропущены кадры около отпускания или первого касания.")

    # При неподвижной камере и движении в одной плоскости один и тот же
    # мяч сохраняет видимый размер. Сравниваем контур около отпускания
    # с первым коротким участком уверенного свободного движения.
    near_release = (t >= release - .07) & (t <= t[selected[0]])
    _require_continuity(t[near_release], dt, "release_gap",
                        "Около отпускания пропущены кадры с мячом. Переснимите опыт без перекрытий.",
                        limit_frames=1.5)
    flight_radius = float(np.median(radius[selected[:max(3, ceil(.045 / dt))]]))
    near_radius = radius[near_release]
    verified_radius = np.isfinite(near_radius).all() and np.isfinite(flight_radius) and flight_radius > 0
    radius_limit = max(1.5, .20 * flight_radius) if verified_radius else None
    radius_deviation = float(np.max(np.abs(near_radius - flight_radius))) if verified_radius else None
    if not verified_radius or radius_deviation > radius_limit:
        raise EventRejection("release_contour",
                             "Около отпускания контур мяча заметно меняется. Покажите весь мяч и видимый отрыв от руки.",
                             release_candidate_s=release, flight_radius_px=flight_radius if verified_radius else None,
                             radius_deviation_px=radius_deviation, radius_limit_px=radius_limit)

    # Вершину поздней параболы сверяем с ранними кадрами, исключёнными
    # из подгонки. Иначе движение из руки могло начаться по другому закону.
    u_position = max(.5, fit.rms_m, float(np.std(y[stationary], ddof=1)))
    early = (t > release) & (t < t[selected[0]])
    basis = np.polynomial.polynomial.polyvander(t[selected] - fit.t_ref_s, 2)
    inverse = np.linalg.pinv(basis)
    early_basis = np.polynomial.polynomial.polyvander(t[early] - fit.t_ref_s, 2)
    fit_noise = fit.rms_m * sqrt(len(selected) / (len(selected) - 3))
    u_prediction = fit_noise * np.linalg.norm(early_basis @ inverse, axis=1)
    early_residual = np.abs(y[early] - fitted_acceleration(fit, t[early]))
    early_limit = 3 * np.hypot(u_position, u_prediction)
    if np.any(early_residual > early_limit):
        worst = int(np.argmax(early_residual / early_limit))
        raise EventRejection("release_kinematics",
                             "Ранние кадры расходятся со свободной траекторией. Отпустите неподвижный мяч без толчка.",
                             release_candidate_s=release, residual_px=float(early_residual[worst]),
                             residual_limit_px=float(early_limit[worst]), sample_s=float(t[early][worst]))
    # Ускорение и координата подогнаны в пикселях. Учитываем слабую
    # различимость начала и ошибку скорости в вершине параболы.
    acceleration = fit.acceleration_m_s2
    derivative = np.array([0, 1, 2 * (release - fit.t_ref_s)])
    u_vertex = fit_noise * float(np.linalg.norm(derivative @ inverse)) / acceleration
    release_unc = hypot(dt / sqrt(12), sqrt(2 * u_position / acceleration) / sqrt(3), u_vertex)
    return fit, release, stationary_position, release_unc, u_position


def _local_hold_start(t, y, dt, first):
    """По нижней половине траектории локализовать покой перед отпусканием."""
    i = first.index
    count = max(3, ceil(_BASELINE_WINDOW_S / dt))
    baseline = float(np.median(y[:count]))
    displacement = y[i] - baseline
    terminal = np.flatnonzero((y[:i] > baseline + .5 * displacement)
                              & (t[:i] < t[i] - max(.006, .45 * dt)))
    if len(terminal) < MIN_POINTS or np.any(np.diff(t[terminal]) > 2.5 * dt):
        return None
    seed = fit_constant_acceleration(t[terminal], y[terminal])
    if seed.acceleration_m_s2 <= 3 * seed.acceleration_err_m_s2:
        return None
    release, _ = _vertex(seed)
    start = int(np.searchsorted(t, release - _STATIONARY_WINDOW_S - 2 * dt))
    if start <= 0 or start + count >= terminal[0]:
        return None
    local_baseline = float(np.median(y[start:start + count]))
    if local_baseline <= baseline + _DEPARTURE_FRACTION * displacement:
        return None
    return start


def _find_release(t, y, radius, dt, first):
    try:
        return _release(t, y, radius, dt, first), {"release_window": "recording_start"}
    except EventRejection as initial:
        if initial.code != "fall_fit":
            raise
        start = _local_hold_start(t, y, dt, first)
        if start is None:
            raise
        window = {"release_window": "local_hold", "local_hold_start_s": float(t[start]),
                  "initial_fit": initial.evidence}
        try:
            # Вторая подгонка проходит тот же контроль числа кадров,
            # покоя, контура и ранней траектории. Seed не выдаётся как измерение.
            return _release(t, y, radius, dt, first, baseline_start=start), window
        except EventRejection as error:
            error.evidence.update(window)
            raise


def _bounce_fit(t, y, dt, first, second):
    last_time = second.approximate_s if second is not None else t[-1]
    section = (t >= first.approximate_s) & (t <= last_time)
    _require_continuity(t[section], dt, "bounce_gap", "Первый отскок перекрыт или снят с пропусками.")
    trim = max(.006, .45 * dt)
    interior = section & (t > first.approximate_s + trim)
    if second is not None:
        interior &= t < last_time - trim
    if interior.sum() < MIN_POINTS:
        raise EventRejection("bounce_points", "Первый отскок снят с недостаточной частотой кадров.",
                             selected_points=int(interior.sum()), minimum_points=MIN_POINTS)
    fit = fit_constant_acceleration(t[interior], y[interior])
    if (fit.acceleration_m_s2 <= 3 * fit.acceleration_err_m_s2
            or fit.rms_m > max(1.5, .025 * np.ptp(y[section]))):
        raise EventRejection("bounce_fit", "Наблюдаемую траекторию первого отскока нельзя описать одной параболой.",
                             rms_px=fit.rms_m)
    apex, position = _vertex(fit)
    left = t[interior & (t < apex)]
    right = t[interior & (t >= apex)]
    if len(left) < 3 or len(right) < 3 or right[0] - left[-1] > 1.5 * dt:
        raise EventRejection("apex_unseen", "Нужны видимые подъём, вершина и спуск первого отскока.",
                             left_points=len(left), right_points=len(right), apex_candidate_s=apex)
    return fit, apex, position


def _rebound_interval(t, y, dt, contacts, rest, first_reference, position_noise):
    first = contacts[0]
    if first.kind != "bounce":
        raise EventRejection("bounce_incomplete", "После первого касания нет наблюдаемого отскока.",
                             contact_candidates=len(contacts), first_contact_type=first.kind)
    second = contacts[1] if len(contacts) >= 2 else None
    # Малый следующий отскок может сделать разворот слабо выраженным
    # относительно высоты сброса. Проверяем самый ранний локальный разворот
    # у поверхности до позднего кандидата, а не после его принятия.
    prominence = max(3., 3 * (rest.uncertainty_px if first_reference else position_noise))
    candidates, _ = find_peaks(y, prominence=prominence)
    last = len(t) if second is None else second.index
    earlier = [i for i in candidates
               if first.index < i < last and y[i] >= y[first.index] - prominence]
    selection = "turn_points" if second is not None else "not_observed"
    if earlier:
        index = int(earlier[0])
        second = Contact(index, float(t[index]), "bounce")
        selection = "resting_center_low_rebound" if first_reference else "local_turn"
    fit, apex, apex_y = _bounce_fit(t, y, dt, first, second)
    if second is None:
        return second, fit, apex, apex_y, None, selection
    impact = _impact(t, dt, second, fit, rest.level_px if rest is not None else None)
    if selection == "resting_center_low_rebound" and not impact[2]:
        raise EventRejection("weak_contact_unresolved",
                             "Слабый разворот не совпадает с видимым уровнем покоя мяча.",
                             contact_candidate_s=second.approximate_s)
    return second, fit, apex, apex_y, impact, selection


def _contact_level_from_branches(t, dt, first, fall, bounce):
    """Установить уровень по стыку ветвей в наблюдаемой окрестности первого удара."""
    lo, hi = _contact_bracket(t, dt, first)

    def difference(time):
        return fitted_acceleration(fall, time) - fitted_acceleration(bounce, time)

    if not difference(lo) <= 0 <= difference(hi):
        raise EventRejection("contact_level_unresolved",
                             "Видимые участки падения и подъёма не задают общий уровень первого касания.",
                             left_s=lo, right_s=hi)
    time = brentq(difference, lo, hi)
    fall_speed = fall.velocity_m_s + fall.acceleration_m_s2 * (time - fall.t_ref_s)
    bounce_speed = bounce.velocity_m_s + bounce.acceleration_m_s2 * (time - bounce.t_ref_s)
    if not fall_speed > 0 > bounce_speed:
        raise EventRejection("contact_level_unresolved",
                             "В окрестности первого касания должны быть видны спуск и подъём мяча.")
    level = float(fitted_acceleration(fall, time))
    position_unc = max(.5, fall.rms_m, bounce.rms_m,
                       max(fall_speed, -bounce_speed) * max(time - lo, hi - time) / sqrt(3))
    return level, position_unc, time


def _fall_measurement(track, fit, release, u_release, contact, u_contact,
                      resting_reference, fps_rel_unc):
    duration = contact - release
    track["y_fall_fit_px"] = fitted_acceleration(fit, track.t).where(track.t.between(release, contact))
    return quantity(duration, "s", {
        "release_selection": u_release, "contact_selection": u_contact,
        "contact_deformation": 0.0 if resting_reference else None,
        **time_terms(duration, fps_rel_unc),
    })


def measure_events(track, fps, fps_rel_unc, *, measure_bounce, scale=None, relative_scale=None):
    """Вернуть наблюдаемые величины и обособленную оценку пригодности."""
    visible = track.dropna(subset=["y_px"])
    t = visible.t.to_numpy(float)
    y = visible.y_px.to_numpy(float)
    radius = visible.radius_px.to_numpy(float)
    dt = 1 / fps
    quantities = {}
    first = None
    try:
        turns, rest = _surface_observations(t, y, dt)
        contacts = _contact_candidates(t, turns, rest, dt)
        first = contacts[0]
        release_fit, window = _find_release(t, y, radius, dt, first)
        fit, release, top, u_release, u_top = release_fit
        # Поздний покой уточняет время мягкого приземления. Для разворота
        # первый контакт определяют по месту разворота и смежным ветвям.
        level = rest.level_px if rest is not None and first.kind == "settling" else None
        contact, u_contact, contact_reference = _impact(t, dt, first, fit, level)
    except ValueError as exc:
        rejection = _rejection(exc)
        if first is not None:
            rejection["evidence"]["contact_candidate_frame"] = int(visible.frame.iloc[first.index])
        diagnostics = {"fall_events": rejection}
        if measure_bounce:
            diagnostics["first_bounce"] = rejection.copy()
        return diagnostics, quantities

    diagnostics = {"fall_events": {
        "status": "ok", "reason": "", "release_s": release, "first_contact_s": contact,
        "contact_type": first.kind, "contact_frame": int(visible.frame.iloc[first.index]),
        "release_y_px": top, "fall_fit_rms_px": fit.rms_m,
        "contact_reference": "resting_center" if contact_reference else "trajectory_turn",
        **window,
    }}
    diagnostics["resting_tail"] = {"status": "unobserved"} if rest is None else {
        "status": "ok", "center_y_px": rest.level_px, "uncertainty_px": rest.uncertainty_px,
        "confirmed_from_frame": int(visible.frame.iloc[rest.confirmed_from]),
    }
    # График в пикселях доступен для проверки длительности без линейки.
    quantities["fall_duration_s"] = _fall_measurement(
        track, fit, release, u_release, contact, u_contact, contact_reference, fps_rel_unc,
    )
    if not measure_bounce:
        return diagnostics, quantities

    try:
        rest_matches_first = (rest is not None and first.kind == "bounce"
                              and _impact(t, dt, first, fit, rest.level_px)[2])
        second, bounce, apex, apex_y, second_impact, selection = _rebound_interval(
            t, y, dt, contacts, rest, rest_matches_first, u_top,
        )
        try:
            branch_level = _contact_level_from_branches(t, dt, first, fit, bounce)
        except EventRejection:
            if second is None:
                raise
            branch_level = None
        level_intersection = None
        if branch_level is not None:
            _, _, contact = branch_level
            lo, hi = _contact_bracket(t, dt, first)
            u_contact = max(contact - lo, hi - contact) / sqrt(3)
            diagnostics["fall_events"].update(first_contact_s=contact,
                                              contact_reference="first_contact_bracket")
            quantities["fall_duration_s"] = _fall_measurement(
                track, fit, release, u_release, contact, u_contact, False, fps_rel_unc,
            )
        if second is None:
            level, u_level, level_intersection = branch_level
            if max(y[-1], fitted_acceleration(bounce, t[-1])) >= level:
                raise EventRejection("bounce_end_unresolved",
                                     "Трек достигает поверхности, но следующее касание не различимо.",
                                     last_observed_s=float(t[-1]), contact_level_px=level)
            second_time, bounce_reference = None, "first_contact_bracket"
            level_method = "branch_intersection"
        else:
            second_time, u_second, second_reference = second_impact
            if second_reference and branch_level is not None:
                first_level, _, _ = branch_level
                level_limit = max(2.5, 3 * hypot(fit.rms_m, bounce.rms_m, rest.uncertainty_px))
                if abs(first_level - rest.level_px) > level_limit:
                    raise EventRejection("contact_levels",
                                         "Первое касание и конечный покой наблюдаются на разных уровнях.",
                                         first_center_px=first_level, resting_center_px=rest.level_px,
                                         consistency_limit_px=level_limit)
            first_y, second_y = y[first.index], y[second.index]
            speed_at_first = fit.velocity_m_s + fit.acceleration_m_s2 * (contact - fit.t_ref_s)
            speed_at_second = bounce.velocity_m_s + bounce.acceleration_m_s2 * (second_time - bounce.t_ref_s)
            if abs(first_y - second_y) > max(2.5, 2 * dt * abs(speed_at_first)):
                raise EventRejection("contact_levels", "Два касания произошли на разных уровнях или измерены ненадёжно.",
                                     first_center_px=float(first_y), second_center_px=float(second_y))
            if rest_matches_first and second_reference:
                level, u_level = rest.level_px, rest.uncertainty_px
                bounce_reference = level_method = "resting_center"
            else:
                bounce_reference = "both_trajectory_turns"
                if branch_level is not None:
                    level, u_level, level_intersection = branch_level
                    u_level = max(u_level, abs(level - second_y), abs(speed_at_second) * u_second)
                    level_method = "branch_intersection"
                else:
                    level = float((first_y + second_y) / 2)
                    u_level = max(.5, abs(first_y - second_y) / 2,
                                  abs(speed_at_first) * u_contact, abs(speed_at_second) * u_second)
                    level_method = "turn_centers"
        if not top < apex_y < level:
            raise EventRejection("height_order", "Высоты отпускания и первого отскока не согласуются с записью.",
                                 release_center_px=top, apex_center_px=apex_y, contact_center_px=level)
    except ValueError as exc:
        diagnostics["first_bounce"] = _rejection(exc)
        return diagnostics, quantities
    diagnostics["first_bounce"] = {
        "status": "ok", "reason": "", "first_contact_s": contact, "apex_s": apex,
        "second_contact_s": second_time, "contact_level_px": level,
        "first_contact_frame": int(visible.frame.iloc[first.index]),
        "second_contact_frame": int(visible.frame.iloc[second.index]) if second is not None else None,
        "apex_fit_rms_px": bounce.rms_m,
        "contact_reference": bounce_reference, "contact_level_method": level_method,
        "contact_level_intersection_s": level_intersection,
        "second_contact_selection": selection,
    }
    if scale is None:
        diagnostics["first_bounce"].update(
            status="needs_measurement", reason="Укажите мерный отрезок в плоскости движения мяча.",
            reason_code="missing_scale", evidence={},
        )
        return diagnostics, quantities
    for key, height_px, u_tracking in (
        ("drop_height_m", level - top, u_top),
        ("first_bounce_height_m", level - apex_y, max(.5, bounce.rms_m)),
    ):
        height = height_px * scale
        quantities[key] = quantity(height, "m", {
            "tracking": u_tracking * scale, "contact_selection": u_level * scale,
            "contact_deformation": 0.0 if bounce_reference == "resting_center" else None,
            **scale_terms(height, relative_scale),
        })
    return diagnostics, quantities
