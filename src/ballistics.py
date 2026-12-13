"""Бросок, машина Атвуда и метод Стокса по треку одного тела."""

from __future__ import annotations

from math import atan2, copysign, degrees, hypot, isfinite

import numpy as np
import pandas as pd

from src.motion import (color, fit_line, fitted_acceleration, metric, number, read_tracks, samples,
                        scale_terms, time_terms)
from src.physics import fit_constant_acceleration
from src.result import quantity


def _status(summary, status, reason):
    summary.update(status=status, reason=reason)


def _prepare(video, ruler, fps, fps_rel_unc, start_s, end_s, ball_config, ruler_axis="vertical"):
    tracks, summary = read_tracks(video, {"ball": color(ball_config)}, fps=fps,
                                  start_s=start_s, end_s=end_s)
    summary["fps_rel_unc"] = fps_rel_unc
    track = tracks["ball"]
    if summary["status"] != "ok":
        return track, summary, None, None, {}
    try:
        valid = samples(track, ["x_px", "y_px"])
    except ValueError as exc:
        _status(summary, "unusable", str(exc))
        return track, summary, None, None, {}
    first, last = int(valid.frame.iloc[0]), int(valid.frame.iloc[-1])
    start_gap, end_gap = first - int(track.frame.iloc[0]), int(track.frame.iloc[-1]) - last
    summary["diagnostics"].update(
        tracking_coverage=len(valid) / len(track),
        first_valid_s=float(valid.t.iloc[0]), last_valid_s=float(valid.t.iloc[-1]),
        longest_gap_frames=max(start_gap, end_gap, int(np.diff(valid.frame).max()) - 1),
    )
    if max(start_gap, end_gap) > len(track) / 3:
        _status(summary, "unusable", "Детекции отсутствуют у одного из краёв выбранного участка.")
        return track, summary, None, None, {}
    if ruler is None:
        # Форма движения и разрешение в пикселях проверяются и без масштаба.
        valid = valid.assign(x_m=valid.x_px, y_m=-valid.y_px)
        return track, summary, valid, 1.0, {}
    track, scale, scale_relative_terms = metric(track, ruler, summary)
    _orient(track, summary["calibration"], ruler_axis, scale_relative_terms["ruler_clicks"])
    return track, summary, track.loc[valid.index], scale, scale_relative_terms


def _orient(track, calibration, ruler_axis, angle_unc_rad):
    start, stop = calibration["ruler"]["points_px"]
    dx, dy = stop[0] - start[0], start[1] - stop[1]
    length = hypot(dx, dy)
    if ruler_axis == "horizontal":
        if dx == 0:
            raise ValueError("Горизонтальный эталон должен иметь направление вправо в кадре.")
        cosine, sine = abs(dx) / length, copysign(1, dx) * dy / length
    else:
        if dy == 0:
            raise ValueError("Вертикальный эталон должен иметь направление вверх в кадре.")
        cosine, sine = abs(dy) / length, -copysign(1, dy) * dx / length
    x, y = track.x_m, track.y_m
    track["x_m"] = cosine * x + sine * y
    track["y_m"] = -sine * x + cosine * y
    calibration.update(ruler_axis=ruler_axis, frame_roll_deg=degrees(atan2(sine, cosine)),
                       orientation_unc_rad=angle_unc_rad)


def _missing_ruler(summary):
    _status(summary, "needs_measurement",
            "Отметьте две точки эталона в плоскости движения и укажите расстояние между ними.")


def _fit_columns(track, t, **curves):
    times = track.loc[track.t.between(float(t[0]), float(t[-1])), "t"]
    for name, predict in curves.items():
        track.loc[times.index, name] = predict(times)


def _residuals(t, position, predict, scale):
    residual_px = (position - predict(t)) / scale
    return {
        "rms_px": float(np.sqrt(np.mean(residual_px ** 2))),
        "peak_px": float(np.max(np.abs(residual_px))),
        "systematic_px": float(max(abs(np.mean(block)) for block in np.array_split(residual_px, 4))),
    }


def _poor_fit(residuals, span_px):
    return (residuals["rms_px"] > max(2.0, 0.03 * span_px)
            or residuals["peak_px"] > max(5.0, 0.08 * span_px)
            or residuals["systematic_px"] > max(1.0, 0.015 * span_px))


def _motion_budget(value, fit_unc, scale_relative_terms, fps_rel_unc, power=1):
    return {"fit": fit_unc, **scale_terms(value, scale_relative_terms),
            **time_terms(value, fps_rel_unc, power=power)}


def _weighted(sensitivity, uncertainty):
    return None if uncertainty is None else abs(sensitivity) * uncertainty


def _launch_fit_unc(t, y, vertical_fit, launch_s):
    # Та же парабола, но здесь нужна ковариация c1 и c2 для производной в t_launch.
    _, cov = np.polyfit(t - vertical_fit.t_ref_s, y, 2, cov=True)
    derivative = np.array([2 * (launch_s - vertical_fit.t_ref_s), 1.0, 0.0])
    return float(np.sqrt(max(0.0, derivative @ cov @ derivative)))


def _launch_quantities(t, y, horizontal, vertical, launch_s, launch_unc_s, scale_relative_terms,
                       fps_rel_unc, orientation_unc, dvx_dangle, dvy_dangle):
    vx = horizontal.velocity
    vy = vertical.velocity_m_s + vertical.acceleration_m_s2 * (launch_s - vertical.t_ref_s)
    speed = hypot(vx, vy)
    if speed == 0:
        return {}
    ux = horizontal.velocity_unc
    uy = _launch_fit_unc(t, y, vertical, launch_s)
    speed_unc = hypot(vx / speed * ux, vy / speed * uy)
    if speed <= 3 * hypot(ux, uy):
        return {}
    u_release = _weighted(vertical.acceleration_m_s2, launch_unc_s)
    angle = degrees(atan2(vy, vx))
    if angle == -180.0:
        angle = 180.0
    speed_budget = _motion_budget(speed, speed_unc, scale_relative_terms, fps_rel_unc)
    speed_budget.update(launch_time=_weighted(vy / speed, u_release),
                        ruler_orientation=_weighted(vx / speed * dvx_dangle + vy / speed * dvy_dangle,
                                                    orientation_unc))
    vy_budget = _motion_budget(vy, uy, scale_relative_terms, fps_rel_unc)
    vy_budget.update(launch_time=u_release, ruler_orientation=_weighted(dvy_dangle, orientation_unc))
    # Изменение масштаба или шага кадров умножает обе компоненты скорости
    # на один коэффициент. launch_s отмечен в той же шкале времени, что и кадры.
    angle_sensitivity = degrees(vx / speed / speed)
    angle_budget = {
        "fit": hypot(degrees(vy / speed / speed) * ux, angle_sensitivity * uy),
        "ruler_length": 0.0, "ruler_clicks": 0.0, "fps": 0.0,
        "launch_time": _weighted(angle_sensitivity, u_release),
        "ruler_orientation": _weighted(angle_sensitivity * dvy_dangle
                                       - degrees(vy / speed / speed) * dvx_dangle, orientation_unc),
    }
    return {
        "launch_vy_m_s": quantity(vy, "m/s", vy_budget),
        "launch_speed_m_s": quantity(speed, "m/s", speed_budget),
        "launch_angle_deg": quantity(angle, "°", angle_budget),
    }


def analyze_projectile(video, *, ruler=None, fps=None, fps_rel_unc=None, start_s=0, end_s=None,
                       ball_config=None, launch_s=None, launch_unc_s=None, ruler_axis="vertical"):
    """Подогнать x(t) и y(t) на указанном участке свободного полёта."""
    fps_rel_unc = number("fps_rel_unc", fps_rel_unc, optional=True)
    launch_s = number("launch_s", launch_s, optional=True)
    launch_unc_s = number("launch_unc_s", launch_unc_s, optional=True)
    if ruler_axis not in ("vertical", "horizontal"):
        raise ValueError("ruler_axis должен быть vertical или horizontal.")
    track, summary, valid, scale, scale_relative_terms = _prepare(
        video, ruler, fps, fps_rel_unc, start_s, end_s, ball_config, ruler_axis)
    if valid is None:
        return track, summary

    t = valid.t.to_numpy(float)
    x, y = valid.x_m.to_numpy(float), valid.y_m.to_numpy(float)
    diagnostics = summary["diagnostics"]
    diagnostics.update(launch_s=launch_s, launch_unc_s=launch_unc_s, axes="X вправо, Y вверх")
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            horizontal = fit_line(t, x)
            vertical = fit_constant_acceleration(t, y)
            horizontal_check = fit_constant_acceleration(t, x)
            vertical_line = fit_line(t, y)
            x_residuals = _residuals(t, x, horizontal.predict, scale)
            y_residuals = _residuals(t, y, lambda ts: fitted_acceleration(vertical, ts), scale)
            curvature_factor = (t[-1] - t[0]) ** 2 / (8 * scale)
            x_curvature_px = abs(horizontal_check.acceleration_m_s2) * curvature_factor
            y_curvature_px = abs(vertical.acceleration_m_s2) * curvature_factor
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        _status(summary, "unusable", f"Не удалось подогнать траекторию. {exc}")
        return track, summary
    diagnostics.update(x_residuals=x_residuals, y_residuals=y_residuals,
                       horizontal_curvature_px=float(x_curvature_px), vertical_curvature_px=float(y_curvature_px))
    if ruler is not None:
        _fit_columns(track, t, x_fit_m=horizontal.predict, y_fit_m=lambda ts: fitted_acceleration(vertical, ts))
    resolved_ax = abs(horizontal_check.acceleration_m_s2) > 3 * horizontal_check.acceleration_err_m_s2
    if (_poor_fit(x_residuals, np.ptp(x) / scale) or _poor_fit(y_residuals, np.ptp(y) / scale)
            or (resolved_ax and x_curvature_px >= 2.0)):
        _status(summary, "unusable", "Выбранный участок отклоняется от свободного полёта. "
                "Уточните границы участка и проверьте детекции.")
        return track, summary
    g = -vertical.acceleration_m_s2
    if g <= 3 * vertical.acceleration_err_m_s2 or y_curvature_px < 2.0:
        _status(summary, "unusable", "По треку не разрешается направленное вниз ускорение. "
                "Проверьте ориентацию видео и выберите более длинный участок полёта.")
        return track, summary
    if ruler is None:
        _missing_ruler(summary)
        return track, summary

    vx = horizontal.velocity
    orientation_unc = summary["calibration"]["orientation_unc_rad"]
    g_budget = _motion_budget(g, vertical.acceleration_err_m_s2, scale_relative_terms, fps_rel_unc, power=2)
    g_budget["ruler_orientation"] = _weighted(horizontal_check.acceleration_m_s2, orientation_unc)
    vx_budget = _motion_budget(vx, horizontal.velocity_unc, scale_relative_terms, fps_rel_unc)
    vx_budget["ruler_orientation"] = _weighted(vertical_line.velocity, orientation_unc)
    summary["quantities"].update(g_m_s2=quantity(g, "m/s²", g_budget),
                                 vx_m_s=quantity(vx, "m/s", vx_budget))
    summary.setdefault("warnings", []).append("Модель предполагает съёмку в плоскости полёта, "
                                                "горизонтальную ось X и пренебрежимо малое сопротивление воздуха.")
    if launch_s is None:
        _status(summary, "needs_measurement",
                "Для начальной скорости и угла отметьте кадр отрыва тела.")
        return track, summary
    launch_delay = float(t[0] - launch_s)
    diagnostics["first_detection_after_launch_s"] = launch_delay
    frame_time = 1 / summary["fps"]
    if launch_delay < -0.5 * frame_time or launch_delay > 2.5 * frame_time:
        _status(summary, "needs_measurement", "Кадр отрыва должен быть у начала видимого участка полёта. "
                "Уточните отметку и начало интервала.")
        return track, summary
    horizontal_velocity_at_launch = (horizontal_check.velocity_m_s + horizontal_check.acceleration_m_s2
                                     * (launch_s - horizontal_check.t_ref_s))
    initial = _launch_quantities(t, y, horizontal, vertical, launch_s, launch_unc_s,
                                 scale_relative_terms, fps_rel_unc, orientation_unc,
                                 vertical_line.velocity, -horizontal_velocity_at_launch)
    if not initial:
        _status(summary, "unusable", "Начальная скорость не разрешается, угол броска не определён.")
        return track, summary
    summary["quantities"].update(initial)
    return track, summary


def _vertical_gate(x, y, scale):
    horizontal_span = float(np.ptp(x) / scale)
    vertical_span = float(np.ptp(y) / scale)
    diagnostics = {"horizontal_span_px": horizontal_span, "vertical_span_px": vertical_span}
    if vertical_span < 5:
        return diagnostics, "Вертикальное перемещение меньше 5 пикселей и не разрешается."
    if horizontal_span > max(3.0, 0.05 * vertical_span):
        return diagnostics, "Отклонение от вертикали слишком велико. Проверьте ракурс, трек и участок движения."
    return diagnostics, None


def analyze_atwood(video, *, ruler=None, fps=None, fps_rel_unc=None, start_s=0, end_s=None,
                   ball_config=None, mass1_kg=None, mass2_kg=None, mass1_unc_kg=None,
                   mass2_unc_kg=None, pulley_equivalent_mass_kg=None,
                   pulley_equivalent_mass_unc_kg=None):
    """Подогнать ускорение первого груза по оси вниз и получить g из уравнения машины."""
    fps_rel_unc = number("fps_rel_unc", fps_rel_unc, optional=True)
    mass1_kg = number("mass1_kg", mass1_kg, optional=True, positive=True)
    mass2_kg = number("mass2_kg", mass2_kg, optional=True, positive=True)
    mass1_unc_kg = number("mass1_unc_kg", mass1_unc_kg, optional=True)
    mass2_unc_kg = number("mass2_unc_kg", mass2_unc_kg, optional=True)
    pulley_equivalent_mass_kg = number("pulley_equivalent_mass_kg", pulley_equivalent_mass_kg,
                                      optional=True)
    pulley_equivalent_mass_unc_kg = number("pulley_equivalent_mass_unc_kg",
                                          pulley_equivalent_mass_unc_kg, optional=True)
    track, summary, valid, scale, scale_relative_terms = _prepare(
        video, ruler, fps, fps_rel_unc, start_s, end_s, ball_config)
    if valid is None:
        return track, summary

    t = valid.t.to_numpy(float)
    x, y = valid.x_m.to_numpy(float), -valid.y_m.to_numpy(float)
    diagnostics = summary["diagnostics"]
    diagnostics.update(axis="Положительное направление для груза 1 вниз", mass1_kg=mass1_kg,
                       mass2_kg=mass2_kg, pulley_equivalent_mass_kg=pulley_equivalent_mass_kg)
    geometry, reason = _vertical_gate(x, y, scale)
    diagnostics.update(geometry)
    if reason is not None:
        _status(summary, "unusable", reason)
        return track, summary
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            fit = fit_constant_acceleration(t, y)
            lateral_fit = fit_constant_acceleration(t, x)
            residuals = _residuals(t, y, lambda ts: fitted_acceleration(fit, ts), scale)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        _status(summary, "unusable", f"Не удалось подогнать траекторию. {exc}")
        return track, summary
    diagnostics["vertical_residuals"] = residuals
    if ruler is not None:
        track["y_down_m"] = -track["y_m"]
        _fit_columns(track, t, y_down_fit_m=lambda ts: fitted_acceleration(fit, ts))
    if _poor_fit(residuals, geometry["vertical_span_px"]):
        _status(summary, "unusable", "Трек отклоняется от движения с постоянным ускорением. "
                "Исключите толчок, остановку и ошибочные детекции.")
        return track, summary
    if ruler is None:
        _missing_ruler(summary)
        return track, summary

    a, u_a = fit.acceleration_m_s2, fit.acceleration_err_m_s2
    a_budget = _motion_budget(a, u_a, scale_relative_terms, fps_rel_unc, power=2)
    a_budget["ruler_orientation"] = _weighted(lateral_fit.acceleration_m_s2,
                                               summary["calibration"]["orientation_unc_rad"])
    summary["quantities"]["acceleration_m_s2"] = quantity(a, "m/s²", a_budget)
    summary.setdefault("warnings", []).append("Формула для g предполагает нерастяжимую невесомую нить "
                                                "без проскальзывания, малое трение и учтённую инерцию блока.")
    if mass1_kg is None or mass2_kg is None:
        _status(summary, "needs_measurement", "Укажите массы отслеживаемого и второго грузов.")
        return track, summary
    total_mass = mass1_kg + mass2_kg + (pulley_equivalent_mass_kg or 0)
    if not isfinite(total_mass):
        raise ValueError("Сумма масс выходит за численный диапазон. Проверьте единицы измерения.")
    delta = mass1_kg - mass2_kg
    relative_contrast = abs(delta) / total_mass
    known_unc = [u for u in (mass1_unc_kg, mass2_unc_kg) if u is not None]
    u_delta = hypot(*known_unc) if known_unc else None
    if u_delta is not None and not isfinite(u_delta):
        raise ValueError("Неопределённость разности масс выходит за численный диапазон.")
    diagnostics.update(mass_contrast=relative_contrast, mass_difference_kg=delta,
                       mass_difference_unc_kg=u_delta if len(known_unc) == 2 else None,
                       mass_difference_known_unc_kg=u_delta)
    if relative_contrast < 0.02 or (u_delta is not None and abs(delta) <= 3 * u_delta):
        _status(summary, "unusable", "Для расчёта g нужна лучше разрешимая разность масс. "
                "Увеличьте разность или уточните взвешивание.")
        return track, summary
    if abs(a) <= 3 * u_a:
        _status(summary, "unusable", "Знак ускорения груза не разрешается по подгонке. "
                "Для расчёта g нужен более длинный участок движения.")
        return track, summary
    if copysign(1, a) != copysign(1, delta):
        _status(summary, "unusable", "Знак ускорения противоречит разности масс. "
                "Проверьте, какой груз отслеживается, и ориентацию видео.")
        return track, summary
    if pulley_equivalent_mass_kg is None:
        _status(summary, "needs_measurement", "Укажите эквивалентную массу блока I/R². "
                "Для расчёта в приближении идеального блока явно задайте ноль.")
        return track, summary

    mass_ratio = delta / total_mass
    g = a / mass_ratio
    # Обе массы входят одновременно в числитель и знаменатель выражения для g.
    budget = {name: _weighted(1 / mass_ratio, uncertainty) for name, uncertainty in a_budget.items()}
    budget.update(mass1=_weighted(g / total_mass - g / delta, mass1_unc_kg),
                  mass2=_weighted(g / total_mass + g / delta, mass2_unc_kg),
                  pulley_equivalent_mass=_weighted(g / total_mass, pulley_equivalent_mass_unc_kg))
    summary["quantities"]["g_m_s2"] = quantity(g, "m/s²", budget)
    if pulley_equivalent_mass_kg == 0:
        summary["warnings"].append("Принят идеальный блок с нулевой эквивалентной массой.")
    return track, summary


def _terminal_fit(t, y, scale):
    fit = fit_line(t, y)
    residuals = _residuals(t, y, fit.predict, scale)
    first_half = t <= t[0] + (t[-1] - t[0]) / 2
    if min(first_half.sum(), (~first_half).sum()) < 4:
        raise ValueError("Для проверки постоянства скорости нужны детекции в обеих половинах участка.")
    first = fit_line(t[first_half], y[first_half])
    second = fit_line(t[~first_half], y[~first_half])
    change = abs(second.velocity - first.velocity)
    tolerance = 0.10 * abs(fit.velocity)
    diagnostics = {
        "vertical_residuals": residuals,
        "half_velocity_ratio": change / abs(fit.velocity) if fit.velocity else None,
        "half_velocity_change_px_s": change / scale,
        "half_velocity_tolerance_px_s": tolerance / scale,
    }
    if fit.velocity <= 3 * fit.velocity_unc:
        return fit, diagnostics, "Установившееся падение по треку не разрешается."
    if (change > tolerance or min(first.velocity, second.velocity) <= 0
            or _poor_fit(residuals, np.ptp(y) / scale)):
        return fit, diagnostics, ("Выберите участок установившегося падения. Скорость меняется "
                                  "либо видны отклонения от линейной траектории.")
    return fit, diagnostics, None


def analyze_stokes(video, *, ruler=None, fps=None, fps_rel_unc=None, start_s=0, end_s=None,
                   ball_config=None, diameter_m=None, sphere_density_kg_m3=None,
                   fluid_density_kg_m3=None, vessel_width_m=None, g_m_s2=9.81, diameter_unc_m=None,
                   sphere_density_unc_kg_m3=None, fluid_density_unc_kg_m3=None, g_unc_m_s2=None):
    """Оценить установившуюся скорость и проверить применимость формулы Стокса."""
    fps_rel_unc = number("fps_rel_unc", fps_rel_unc, optional=True)
    diameter_m = number("diameter_m", diameter_m, optional=True, positive=True)
    sphere_density_kg_m3 = number("sphere_density_kg_m3", sphere_density_kg_m3,
                                  optional=True, positive=True)
    fluid_density_kg_m3 = number("fluid_density_kg_m3", fluid_density_kg_m3,
                                 optional=True, positive=True)
    vessel_width_m = number("vessel_width_m", vessel_width_m, optional=True, positive=True)
    g_m_s2 = number("g_m_s2", g_m_s2, positive=True)
    diameter_unc_m = number("diameter_unc_m", diameter_unc_m, optional=True)
    sphere_density_unc_kg_m3 = number("sphere_density_unc_kg_m3", sphere_density_unc_kg_m3,
                                      optional=True)
    fluid_density_unc_kg_m3 = number("fluid_density_unc_kg_m3", fluid_density_unc_kg_m3,
                                     optional=True)
    g_unc_m_s2 = number("g_unc_m_s2", g_unc_m_s2, optional=True)
    track, summary, valid, scale, scale_relative_terms = _prepare(
        video, ruler, fps, fps_rel_unc, start_s, end_s, ball_config)
    if valid is None:
        return track, summary

    t = valid.t.to_numpy(float)
    x, y = valid.x_m.to_numpy(float), -valid.y_m.to_numpy(float)
    diagnostics = summary["diagnostics"]
    diagnostics.update(axis="Y вниз", diameter_m=diameter_m, vessel_width_m=vessel_width_m,
                       sphere_density_kg_m3=sphere_density_kg_m3, fluid_density_kg_m3=fluid_density_kg_m3,
                       assumed_g_m_s2=g_m_s2)
    geometry, reason = _vertical_gate(x, y, scale)
    diagnostics.update(geometry)
    if reason is not None:
        _status(summary, "unusable", reason)
        return track, summary
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            fit, terminal_diagnostics, reason = _terminal_fit(t, y, scale)
            lateral_fit = fit_line(t, x)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        _status(summary, "unusable", f"Не удалось проверить установившуюся скорость. {exc}")
        return track, summary
    diagnostics.update(terminal_diagnostics)
    if ruler is not None:
        track["y_down_m"] = -track["y_m"]
        _fit_columns(track, t, y_down_fit_m=fit.predict)
    if reason is not None:
        _status(summary, "unusable", reason)
        return track, summary
    if ruler is None:
        _missing_ruler(summary)
        return track, summary

    v = fit.velocity
    v_budget = _motion_budget(v, fit.velocity_unc, scale_relative_terms, fps_rel_unc)
    v_budget["ruler_orientation"] = _weighted(lateral_fit.velocity,
                                               summary["calibration"]["orientation_unc_rad"])
    summary["quantities"]["terminal_speed_m_s"] = quantity(v, "m/s", v_budget)
    summary.setdefault("warnings", []).append("Оценка вязкости предполагает сферу вдали от стенок и дна, "
                                                "покоящуюся ньютоновскую жидкость и постоянную температуру.")
    if any(value is None for value in (diameter_m, sphere_density_kg_m3, fluid_density_kg_m3)):
        _status(summary, "needs_measurement", "Укажите диаметр шарика, его плотность и плотность жидкости.")
        return track, summary
    density_excess = sphere_density_kg_m3 - fluid_density_kg_m3
    if density_excess <= 0:
        _status(summary, "unusable", "При падении шарик должен быть плотнее жидкости. Проверьте замеры.")
        return track, summary
    viscosity = density_excess * g_m_s2 * diameter_m * diameter_m / (18 * v)
    if not isfinite(viscosity) or viscosity <= 0:
        raise ValueError("Вязкость выходит за численный диапазон. Проверьте единицы измерения.")
    reynolds = fluid_density_kg_m3 * v * diameter_m / viscosity
    if not isfinite(reynolds) or reynolds <= 0:
        raise ValueError("Число Рейнольдса выходит за численный диапазон. Проверьте единицы измерения.")
    diagnostics.update(viscosity_candidate_pa_s=viscosity, reynolds_candidate=reynolds)
    if vessel_width_m is None:
        _status(summary, "needs_measurement", "Укажите минимальный внутренний поперечный размер сосуда.")
        return track, summary
    width_ratio = diameter_m / vessel_width_m
    if not isfinite(width_ratio):
        raise ValueError("Отношение диаметра к ширине выходит за численный диапазон.")
    diagnostics["diameter_to_vessel_width"] = width_ratio
    viscosity_budget = {name: _weighted(viscosity / v, uncertainty)
                        for name, uncertainty in v_budget.items()}
    viscosity_budget.update(diameter=_weighted(2 * viscosity / diameter_m, diameter_unc_m),
                            sphere_density=_weighted(viscosity / density_excess, sphere_density_unc_kg_m3),
                            fluid_density=_weighted(viscosity / density_excess, fluid_density_unc_kg_m3),
                            g=_weighted(viscosity / g_m_s2, g_unc_m_s2))
    # Re пропорционально v². Плотность жидкости входит и в числитель, и в Δρ.
    reynolds_budget = {name: _weighted(2 * reynolds / v, uncertainty)
                       for name, uncertainty in v_budget.items()}
    reynolds_budget.update(diameter=_weighted(reynolds / diameter_m, diameter_unc_m),
                           sphere_density=_weighted(reynolds / density_excess, sphere_density_unc_kg_m3),
                           fluid_density=_weighted(reynolds / fluid_density_kg_m3 + reynolds / density_excess,
                                                   fluid_density_unc_kg_m3),
                           g=_weighted(reynolds / g_m_s2, g_unc_m_s2))
    reynolds_result = quantity(reynolds, "1", reynolds_budget)
    reynolds_unc = reynolds_result["known_uncertainty"]
    width_ratio_unc = _weighted(1 / vessel_width_m, diameter_unc_m)
    if ((reynolds_unc and abs(reynolds - 0.1) <= reynolds_unc)
            or (width_ratio_unc and abs(width_ratio - 0.02) <= width_ratio_unc)):
        summary["warnings"].append("Область применимости чувствительна к неопределённости замеров у границы.")
    if width_ratio > 0.02 or reynolds >= 0.1:
        issues = []
        if width_ratio > 0.02:
            issues.append("диаметр шарика превышает 2% ширины сосуда")
        if reynolds >= 0.1:
            issues.append("оценка числа Рейнольдса достигает 0,1")
        _status(summary, "unusable", "Формула Стокса для вязкости неприменима, " + " и ".join(issues) + ".")
        return track, summary
    summary["quantities"].update(viscosity_pa_s=quantity(viscosity, "Pa·s", viscosity_budget),
                                 reynolds=reynolds_result)
    return track, summary
