"""Подключение физических моделей к общему формату расчёта."""
from __future__ import annotations

import numpy as np

from src import fall_video, incline, pendulum
from src.motion import number, period_uncertainty, scale_terms, time_terms
from src.physics import PeriodFit
from src.result import quantity

MODELS = frozenset(("fall", "bounce", "projectile", "pendulum", "spring",
                    "incline", "atwood", "collision", "coupled", "stokes"))

SINGLE_BODY_PLOTS = {
    "projectile": [("x_m", "x_fit_m", "Горизонтальная координата, м"),
                   ("y_m", "y_fit_m", "Высота, м")],
    "atwood": [("y_down_m", "y_down_fit_m", "Координата вниз, м")],
    "stokes": [("y_down_m", "y_down_fit_m", "Координата вниз, м")],
}


def _pendulum_result(video, model, options):
    fps_unc = number("fps_rel_unc", options.pop("fps_rel_unc", None), optional=True)
    mass_unc = number("mass_unc_kg", options.pop("mass_unc_kg", None), optional=True)
    spring_unc = number("spring_mass_unc_kg", options.pop("spring_mass_unc_kg", None), optional=True)
    track, original = pendulum.analyze_video(video, model=model, **options)
    summary = dict(original, valid_frames=original.get("paired_frames", original["bob_frames"]),
                   quantities={}, diagnostics={}, warnings=[], legacy=original)
    if "fit" not in original:
        return track, summary

    fit = PeriodFit(**original["fit"])
    coordinate = "x_rel_px" if model == "pendulum" else "y_bob_px"
    valid = track.dropna(subset=[coordinate])
    period = fit.period_s
    sigma = period_uncertainty(fit, valid.t.to_numpy(), valid[coordinate].to_numpy())
    summary["diagnostics"].update(fit=original["fit"], cycles_observed=original["cycles_observed"])
    track["coordinate_fit_px"] = (fit.offset + fit.amplitude *
                                  np.cos(2 * np.pi * (track.t - fit.t_ref_s) / period + fit.phase_rad))
    summary["plot"] = [(coordinate, "coordinate_fit_px", "Координата, пикс.")]
    quantities = summary["quantities"]
    quantities["period_s"] = quantity(period, "s", {"fit": sigma, **time_terms(period, fps_unc)})
    if "g_m_s2" in original:
        g = original["g_m_s2"]
        quantities["g_m_s2"] = quantity(g, "m/s²", {
            "fit": None if sigma is None else 2 * g * sigma / period,
            "length": original["g_unc_from_length_m_s2"], **time_terms(g, fps_unc, power=2),
        })
    if "k_n_m" in original:
        k = original["k_n_m"]
        omega_squared = (2 * np.pi / period)**2
        quantities["stiffness_n_m"] = quantity(k, "N/m", {
            "fit": None if sigma is None else 2 * k * sigma / period,
            "mass": None if mass_unc is None else omega_squared * mass_unc,
            "spring_mass": None if spring_unc is None or original["spring_mass_kg"] is None
            else omega_squared * spring_unc / 3,
            **time_terms(k, fps_unc, power=2),
        })
        if original["spring_mass_kg"] is None:
            summary["warnings"].append("Принята модель лёгкой пружины. Масса пружины не указана.")
    return track, summary


def _incline_result(video, options):
    track, original = incline.analyze_video(video, **options)
    summary = dict(original, quantities={}, diagnostics={}, warnings=[], legacy=original)
    fit = original.get("fit")
    for field in ("fit", "fit_diagnostics", "mu_candidate"):
        if field in original:
            summary["diagnostics"][field] = original[field]
    a = original.get("acceleration_m_s2")
    if a is not None:
        summary["quantities"]["acceleration_m_s2"] = quantity(a, "m/s²", {
            "fit": fit["acceleration_err_m_s2"],
            **scale_terms(a, original["calibration"]["scale_relative_terms"]),
            **time_terms(a, original["fps_rel_unc"], power=2),
        })
    mu = original.get("mu")
    if mu is not None:
        uncertainty = original["uncertainty"]
        summary["quantities"]["mu"] = quantity(mu, "1", uncertainty["contributions_to_mu"])
        summary["warnings"].extend(uncertainty["notes"])
    return track, summary


def analyze_experiment(video, model: str, *, observation=None, **options):
    """Вернуть трек и расчёт, пригодные для публикации общим форматом."""
    fps_rel_unc = options.get("fps_rel_unc")
    if model in ("pendulum", "spring"):
        track, summary = _pendulum_result(video, model, options)
    elif model == "incline":
        track, summary = _incline_result(video, options)
    elif model in ("fall", "bounce"):
        track, summary = fall_video.analyze_video(video, model=model, **options)
    else:
        # Независимые семейства моделей загружаются при выборе соответствующего опыта.
        if model in ("projectile", "atwood", "stokes"):
            from src import ballistics
            analyze = {"projectile": ballistics.analyze_projectile, "atwood": ballistics.analyze_atwood,
                       "stokes": ballistics.analyze_stokes}[model]
        elif model in ("collision", "coupled"):
            from src import two_body
            analyze = {"collision": two_body.analyze_collision, "coupled": two_body.analyze_coupled}[model]
        else:
            raise ValueError(f"Неизвестный опыт {model!r}.")
        track, summary = analyze(video, **options)
        if model in SINGLE_BODY_PLOTS:
            summary["plot"] = [series for series in SINGLE_BODY_PLOTS[model] if series[1] in track]
    if summary.get("fps_source") is None and summary.get("fps") is not None:
        summary["fps_source"] = "override" if options.get("fps") is not None else "container"
    summary.setdefault("fps_rel_unc", fps_rel_unc)
    if observation is not None:
        from src.target_observations import add_target_observation

        add_target_observation(model, track, summary, observation)
    return track, summary
