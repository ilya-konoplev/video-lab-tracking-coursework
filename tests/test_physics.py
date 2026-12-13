"""Проверка физики (Этап 5) на синтетическом треке с ТОЧНО известной истиной.

Видео здесь не нужно: строим трек мяча прямо в метрах — подержали в руке,
уронили с h0, несколько отскоков с коэффициентом восстановления e, мяч лёг на
пол — и добавляем шум, как у реального детектора (1 мм). Затем проверяем, что
src.physics восстанавливает:
  1. g с ошибкой < 1 %, и истинное g попадает в найденный интервал ±2Δg;
  2. e по высотам и e по времени с ошибкой < 2 %;
  3. число полных полётов «пол → пол» = числу отскоков − 1.
Проверяем и на 240 fps (слоу-мо), и на 60 fps.

Запуск:  uv run python -m tests.test_physics
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.physics import Flight, _bounces, analyze, fit_constant_acceleration, fit_period

R = 0.033      # радиус мяча, м (центр мяча при касании пола на высоте R)


def make_bounces(g=9.81, h0=1.0, e=0.8, fps=240.0, n_bounces=4,
                 hold_s=0.3, rest_s=0.3, noise_m=0.001, seed=0) -> pd.DataFrame:
    """Трек центра мяча: рука → падение → n_bounces отскоков → лежит на полу."""
    # моменты касаний пола и скорости отрыва после каждого касания
    t_hit = hold_s + np.sqrt(2 * h0 / g)          # первое касание
    v = e * np.sqrt(2 * g * h0)                   # скорость отрыва после него
    events = [(t_hit, v)]
    for _ in range(n_bounces - 1):
        t_hit += 2 * v / g                        # полёт вверх-вниз длится 2v/g
        v *= e
        events.append((t_hit, v))
    t_end = events[-1][0] + rest_s

    def y_of(t):
        if t < hold_s:                            # в руке
            return R + h0
        if t < events[0][0]:                      # падение из руки
            return R + h0 - 0.5 * g * (t - hold_s) ** 2
        for k, (tk, vk) in enumerate(events[:-1]):
            if t < events[k + 1][0]:              # полёт после k-го касания
                tau = t - tk
                return R + vk * tau - 0.5 * g * tau ** 2
        return R                                  # после последнего касания лежит

    t = np.arange(0, t_end, 1 / fps)
    y = np.array([y_of(ti) for ti in t])
    y += np.random.default_rng(seed).normal(0, noise_m, len(t))
    return pd.DataFrame({"t": t, "y_m": y})


def check(fps: float, verbose=False):
    g_true, e_true, n_b = 9.81, 0.8, 4
    r = analyze(make_bounces(g=g_true, e=e_true, fps=fps, n_bounces=n_b))

    G = r.g
    assert abs(G.g - g_true) / g_true < 0.01, f"{fps} fps: g = {G.g:.3f}"
    assert abs(G.g - g_true) < 2 * G.total, \
        f"{fps} fps: истинное g вне ±2Δg ({G.g:.3f} ± {G.total:.3f})"

    full = [f for f in r.flights if f.complete]
    assert len(full) == n_b - 1, f"{fps} fps: полных полётов {len(full)}"

    B = r.bounces
    assert abs(B.e_height - e_true) / e_true < 0.02, f"e по высотам {B.e_height:.3f}"
    assert abs(B.e_time - e_true) / e_true < 0.02, f"e по времени {B.e_time:.3f}"

    if verbose:
        print(f"{fps:5.0f} fps: g = {G.g:.4f} ± {G.total:.4f} (истина {g_true}), "
              f"e_h = {B.e_height:.4f}, e_T = {B.e_time:.4f} (истина {e_true}), "
              f"полных полётов {len(full)}")


def test_physics_240():
    check(240.0)


def test_physics_60():
    check(60.0)


def test_reviewed_fall_start():
    track = make_bounces()
    result = analyze(track, fall_start_s=0.4)
    first = result.flights[0]
    assert first.kind == "падение"
    assert first.t0 == 0.4
    assert abs(first.g - 9.81) < 0.1


def test_reviewed_contact_ignores_motion_before_release():
    fps = 240
    track = make_bounces(fps=fps)
    track.loc[20:40, "y_m"] -= 0.06
    contact_frame = round((0.3 + np.sqrt(2 / 9.81)) * fps)
    result = analyze(track, fall_start_s=0.4, first_contact_s=contact_frame / fps)
    first = result.flights[0]
    assert first.kind == "падение"
    assert first.t0 == 0.4
    assert abs(first.g - 9.81) < 0.1
    assert len(result.bounces.heights_m) == 4


def test_rejects_flight_spanning_detection_gap():
    track = make_bounces()
    track.loc[track.t.between(0.95, 1.03), "y_m"] = np.nan
    result = analyze(track)
    assert sum(f.complete for f in result.flights) == 2
    assert len(result.bounces.e_by_time) == 1
    assert any("пропуск нескольких кадров" in note for note in result.notes)


def test_signed_acceleration():
    t = np.linspace(8, 10, 60)
    tau = t - 9
    s = 0.32 + 0.7 * tau + 0.5 * 1.25 * tau ** 2
    s[6] = np.nan
    fit = fit_constant_acceleration(t, s)
    assert np.isclose(fit.acceleration_m_s2, 1.25)
    assert np.isclose(fit.velocity_m_s, 0.7 + 1.25 * (fit.t_ref_s - 9))
    assert fit.rms_m < 1e-12


def test_period_with_missing_frames():
    rng = np.random.default_rng(2)
    t = 8 + np.arange(600) / 60 + rng.uniform(-0.002, 0.002, 600)
    period = 1.37
    coordinate = 5 + 35 * np.cos(2 * np.pi * (t - t[0]) / period - 0.4)
    coordinate += rng.normal(0, 0.4, len(t))
    coordinate[200:218] = np.nan
    fit = fit_period(t, coordinate)
    assert abs(fit.period_s - period) < 0.001
    assert abs(fit.amplitude - 35) < 0.1
    assert abs(fit.phase_rad + 0.4) < 0.01
    assert fit.rms < 0.5


def test_period_rejects_constant_track():
    try:
        fit_period(np.arange(20) / 60, np.ones(20))
    except ValueError as exc:
        assert "координата постоянна" in str(exc)
    else:
        raise AssertionError("постоянная координата не имеет определяемого периода")


def test_restitution_skips_missing_flight():
    first = Flight("отскок", 0.0, 0.6, 30, 9.81, 0.01, 0.5, True, 0.44, 0.6)
    third = Flight("отскок", 1.1, 1.5, 20, 9.81, 0.01, 0.5, True, 0.20, 0.4)
    bounces = _bounces([first, None, third], h0=None)
    assert bounces.heights_m == [0.44, 0.20]
    assert bounces.e_by_height == bounces.e_by_time == []


if __name__ == "__main__":
    check(240.0, verbose=True)
    check(60.0, verbose=True)
    test_reviewed_fall_start()
    test_reviewed_contact_ignores_motion_before_release()
    test_rejects_flight_spanning_detection_gap()
    test_signed_acceleration()
    test_period_with_missing_frames()
    test_period_rejects_constant_track()
    test_restitution_skips_missing_flight()
    print("OK")
