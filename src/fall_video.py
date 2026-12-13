"""Падение и отскоки через общий вход, с отдельными измерениями событий."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from src.flight_events import measure_events
from src.motion import (color, fitted_acceleration, metric, number, read_tracks,
                        samples, scale_terms, time_terms)
from src.physics import analyze, fit_constant_acceleration
from src.result import quantity


def analyze_video(video, *, model, ruler=None, fps=None, fps_rel_unc=None, start_s=0,
                  end_s=None, ball_config=None, fall_start_s=None, first_contact_s=None):
    if model not in ("fall", "bounce"):
        raise ValueError(f"Неизвестный анализ полётов {model!r}.")
    fps_rel_unc = number("fps_rel_unc", fps_rel_unc, optional=True)
    fall_start_s = number("fall_start_s", fall_start_s, optional=True)
    first_contact_s = number("first_contact_s", first_contact_s, optional=True)
    tracks, summary = read_tracks(video, {"ball": color(ball_config)}, fps=fps,
                                  start_s=start_s, end_s=end_s)
    return analyze_track(tracks["ball"], summary, model=model, ruler=ruler, fps_rel_unc=fps_rel_unc,
                         fall_start_s=fall_start_s, first_contact_s=first_contact_s)


def analyze_track(track, summary, *, model, ruler=None, fps_rel_unc=None, fall_start_s=None,
                  first_contact_s=None, events_only=False):
    """Физический анализ наблюдаемого трека после штатной проверки покрытия."""
    if model not in ("fall", "bounce"):
        raise ValueError(f"Неизвестный анализ полётов {model!r}.")
    fps_rel_unc = number("fps_rel_unc", fps_rel_unc, optional=True)
    fall_start_s = number("fall_start_s", fall_start_s, optional=True)
    first_contact_s = number("first_contact_s", first_contact_s, optional=True)
    if summary["status"] != "ok":
        return track, summary
    try:
        samples(track, ["y_px"])
    except ValueError as exc:
        summary.update(status="unusable", reason=str(exc))
        return track, summary
    scale, scale_relative_terms = None, None
    if ruler is not None:
        track, scale, scale_relative_terms = metric(track, ruler, summary)
    event_diagnostics, event_quantities = measure_events(
        track, summary["fps"], fps_rel_unc, measure_bounce=model == "bounce",
        scale=scale, relative_scale=scale_relative_terms,
    )
    summary["diagnostics"].update(event_diagnostics)
    summary["quantities"].update(event_quantities)
    if "y_fall_fit_px" in track:
        summary["plot"] = [("y_px", "y_fall_fit_px", "Координата вниз, пикс.")]
    if events_only or (ruler is None and model == "fall"):
        events = event_diagnostics["fall_events" if model == "fall" else "first_bounce"]
        summary.update(status=events["status"], reason=events["reason"])
        summary["warnings"] = ["Вертикаль кадра должна совпадать с направлением силы тяжести."]
        return track, summary
    if ruler is None:
        summary.update(status="needs_measurement", reason="Укажите мерный отрезок в плоскости движения мяча.")
        return track, summary
    first_bounce_ok = model == "bounce" and event_diagnostics["first_bounce"]["status"] == "ok"
    try:
        physics = analyze(track, fall_start_s=fall_start_s, first_contact_s=first_contact_s)
    except ValueError as exc:
        if first_bounce_ok:
            summary["warnings"].append("Дополнительный анализ полного полёта недоступен. " + str(exc))
        else:
            summary.update(status="unusable", reason=str(exc))
        return track, summary
    flights = physics.flights if model == "bounce" else [f for f in physics.flights if f.kind == "падение"]
    summary["diagnostics"].update(flights=[asdict(f) for f in flights],
                                  fall_start_s=fall_start_s, first_contact_s=first_contact_s)
    summary["warnings"] = [note for note in physics.notes if "Δfps" not in note]
    summary["warnings"].append("Вертикаль кадра должна совпадать с направлением силы тяжести.")

    track["y_fit_m"] = np.nan
    for flight in flights:
        inside = track.t.between(flight.t0, flight.t1)
        valid = track.loc[inside].dropna(subset=["y_m"])
        fit = fit_constant_acceleration(valid.t.to_numpy(), valid.y_m.to_numpy())
        track.loc[inside, "y_fit_m"] = fitted_acceleration(fit, track.loc[inside, "t"].to_numpy())
    if flights:
        summary["plot"] = [("y_m", "y_fit_m", "Высота, м")]

    quantities = summary["quantities"]
    if model == "fall":
        first = flights[0] if flights else None
        if first is None or first.g <= 3 * first.g_err or first.rms_mm > max(3 * scale * 1000, 20):
            summary.update(status="unusable",
                           reason="Выберите участок свободного падения после отпускания и до касания.")
            return track, summary
        quantities["g_m_s2"] = quantity(first.g, "m/s²", {
            "fit": first.g_err, **scale_terms(first.g, scale_relative_terms),
            **time_terms(first.g, fps_rel_unc, power=2),
        })
    else:
        bounce = physics.bounces
        summary["diagnostics"]["bounces"] = asdict(bounce)
        if physics.g is not None:
            g = physics.g
            quantities["g_m_s2"] = quantity(g.g, "m/s²", {
                "fit_or_scatter": g.stat, **scale_terms(g.g, scale_relative_terms),
                **time_terms(g.g, fps_rel_unc, power=2),
            })
        for key, value, scatter in (
            ("restitution_height", bounce.e_height, bounce.e_height_err),
            ("restitution_time", bounce.e_time, bounce.e_time_err),
        ):
            if value is not None:
                quantities[key] = quantity(value, "1", {"scatter": scatter, "contact_selection": None})
                if value > 1:
                    summary["warnings"].append("Оценка e больше единицы. Проверьте границы полётов и касания.")
        if not {"restitution_height", "restitution_time"}.intersection(quantities):
            reason = "Для коэффициента восстановления нужны различимые соседние высоты или полные отскоки."
            if first_bounce_ok:
                summary["warnings"].append(reason)
            else:
                summary.update(status="unusable", reason=reason)
    return track, summary
