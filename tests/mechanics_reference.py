"""Создать видео и независимые эталоны для пакетной проверки десяти опытов."""
from __future__ import annotations

import argparse
from itertools import product
import json
from math import atan2, degrees, hypot, pi, sqrt
from pathlib import Path

import cv2
import numpy as np

from tests import incline_reference

G = 9.81
YELLOW_GREEN = (35, 229, 182)
BLUE = (230, 35, 10)
BACKGROUND = (47, 47, 47)
SEED = 2026120300
JITTER_STD_PX = 1.0
SMEAR_WIDTH_PX = 6
MISSING_FRACTION = 0.15
SHIFT = 4


def _quantity(value, tolerance):
    return {"value": float(value), "abs_tol": float(tolerance)}


def _ruler(start, end, scale):
    return {"points_px": [list(start), list(end)], "length_m": hypot(
        end[0] - start[0], end[1] - start[1],
    ) / scale}


def _draw_ruler(frame, ruler):
    start, end = np.array(ruler["points_px"], dtype=float)
    edge = end - start
    tick = np.array([-edge[1], edge[0]]) * (7 / np.linalg.norm(edge))

    def point(p):
        return tuple(np.rint(p).astype(int))

    cv2.line(frame, point(start), point(end), (140, 140, 140), 2)
    for fraction in np.linspace(0, 1, 11):
        base = start + fraction * edge
        cv2.line(frame, point(base), point(base + tick), (166, 166, 166), 2)


def _draw_marker(frame, center, radius, color, smear):
    pixel_unit = 1 << SHIFT
    if not smear.any():
        cv2.circle(frame, tuple(np.rint(center * pixel_unit).astype(int)),
                   round(radius * pixel_unit), color, -1, cv2.LINE_AA, SHIFT)
        return

    # Усреднение семи экспозиций с центром в исходный момент кадра.
    margin = int(np.ceil(radius + np.linalg.norm(smear))) + 3
    x, y = np.floor(center).astype(int) - margin
    size = 2 * margin + 2
    patch = frame[y:y + size, x:x + size]
    overlap = np.zeros(patch.shape[:2], dtype=np.uint16)
    for fraction in np.linspace(-1, 1, SMEAR_WIDTH_PX + 1):
        alpha = np.zeros_like(overlap, dtype=np.uint8)
        offset_center = (center + fraction * smear - (x, y)) * pixel_unit
        cv2.circle(alpha, tuple(np.rint(offset_center).astype(int)),
                   round(radius * pixel_unit), 255, -1, cv2.LINE_AA, SHIFT)
        overlap += alpha
    coverage = overlap[:, :, None] / (255 * (SMEAR_WIDTH_PX + 1))
    patch[:] = np.rint(patch + coverage * (np.asarray(color) - patch))


def _record(path, centers_px, *, size, fps, scale, measurements, quantities, parameters,
            seed=None, radii=(10.0,), guides=(), status="ok"):
    count, markers, _ = centers_px.shape
    width, height = size
    assert len(radii) == markers <= 2
    background = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
    for start, end in guides:
        cv2.line(background, start, end, (118, 118, 118), 2)
    if "ruler" in measurements:
        _draw_ruler(background, measurements["ruler"])

    missing = np.zeros(count, dtype=bool)
    jitter = np.zeros_like(centers_px, dtype=float)
    smear = np.zeros_like(centers_px, dtype=float)
    container_fps = fps
    if seed is not None:
        rng = np.random.default_rng(seed)
        missing[rng.choice(np.arange(1, count - 1), round(count * MISSING_FRACTION),
                           replace=False)] = True
        jitter = rng.normal(0.0, JITTER_STD_PX, centers_px.shape)
        # Направление смаза задаётся касательной к траектории до внесения шума.
        tangent = np.gradient(centers_px, axis=0)
        norm = np.linalg.norm(tangent, axis=2, keepdims=True)
        smear = np.divide(tangent, norm, out=smear, where=norm > 0) * (SMEAR_WIDTH_PX / 2)
        container_fps = fps / 2
        measurements.update(fps=fps, fps_rel_unc=0.002)
        if "ruler" in measurements:
            ruler = measurements["ruler"]
            ruler.update(length_unc_m=ruler["length_m"] * 0.001, click_unc_px=0.5)

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), container_fps, size)
    if not writer.isOpened():
        raise OSError(f"Не удалось записать {path}")
    colors = (YELLOW_GREEN, BLUE)
    try:
        for i, marks in enumerate(centers_px + jitter):
            frame = background.copy()
            if not missing[i]:
                for j, (center, radius) in enumerate(zip(marks, radii)):
                    margin = radius + SMEAR_WIDTH_PX + 4
                    if not np.all((center >= margin) & (center < np.asarray(size) - margin)):
                        raise ValueError(f"{path.name}, кадр {i}: метка {j + 1} выходит за границы")
                    _draw_marker(frame, center, radius, colors[j], smear[i, j])
            writer.write(frame)
    finally:
        writer.release()

    reference = {
        "status": status, "quantities": quantities, "parameters": parameters,
        "capture_fps": fps, "container_fps": container_fps, "frames": count,
        "width_px": width, "height_px": height, "scale_px_per_m": scale,
        "marker_radii_px": list(radii),
        "missing_frames": np.flatnonzero(missing).tolist(), "seed": seed,
        "jitter_std_px": JITTER_STD_PX if seed is not None else 0.0,
        "smear_width_px": SMEAR_WIDTH_PX if seed is not None else 0,
    }
    return measurements, reference


def _vertical_track(center_x, center_y):
    return np.column_stack((np.full_like(center_y, center_x), center_y))[:, None, :]


def _fall(path):
    fps, scale, initial_y, initial_speed = 120, 450, 62, 0.20
    t = np.arange(60) / fps
    # Экранная вертикаль направлена вниз.
    centers = _vertical_track(155, initial_y + scale * (initial_speed * t + G * t**2 / 2))
    measurements = {"ruler": _ruler((65, 75), (65, 615), scale), "fall_start_s": 0.0}
    return _record(path, centers, size=(320, 700), fps=fps, scale=scale,
                   measurements=measurements, quantities={"g_m_s2": _quantity(G, 0.05)},
                   parameters={"g_m_s2": G, "initial_center_px": [155, initial_y],
                               "initial_speed_down_m_s": initial_speed})


def _bounce(path):
    fps, scale, first_contact, e = 120, 500, 0.4, 0.8
    floor_center_y = 480
    rebound_count = 4
    first_height = G * first_contact**2 / 2
    contacts = np.r_[first_contact, first_contact + np.cumsum(
        [2 * first_contact * e**j for j in range(1, rebound_count + 1)],
    )]
    t = np.arange(round((contacts[-1] + 0.18) * fps)) / fps
    height = np.where(t < first_contact, first_height - G * t**2 / 2, 0)
    for lo, hi in zip(contacts, contacts[1:]):
        inside = (lo <= t) & (t < hi)
        height[inside] = G / 2 * (t[inside] - lo) * (hi - t[inside])
    centers = _vertical_track(165, floor_center_y - scale * height)
    measurements = {"ruler": _ruler((60, 75), (60, 475), scale),
                    "fall_start_s": 0.0, "first_contact_s": first_contact}
    quantities = {"g_m_s2": _quantity(G, 0.05), "restitution_height": _quantity(e, 0.02),
                  "restitution_time": _quantity(e, 0.02)}
    return _record(path, centers, size=(320, 530), fps=fps, scale=scale,
                   measurements=measurements, quantities=quantities,
                   parameters={"g_m_s2": G, "initial_height_m": first_height,
                               "restitution": e, "contact_times_s": contacts.tolist(),
                               "complete_rebounds": rebound_count, "floor_center_y_px": floor_center_y},
                   guides=(((95, 490), (275, 490)),))


def _pendulum(path):
    fps, scale, length, amplitude = 30, 400, 0.60, 0.13
    period = 2 * pi * sqrt(length / G)
    t = np.arange(round(8 * period * fps)) / fps
    theta = amplitude * np.cos(2 * pi * t / period)
    pivot = np.array([202, 44])
    bob = pivot + scale * length * np.column_stack((np.sin(theta), np.cos(theta)))
    centers = np.stack((bob, np.broadcast_to(pivot, bob.shape)), axis=1)
    return _record(path, centers, size=(404, 340), fps=fps, scale=scale,
                   measurements={"length_m": length}, radii=(10, 7),
                   quantities={"g_m_s2": _quantity(G, 0.002 * G),
                               "period_s": _quantity(period, 0.001 * period)},
                   parameters={"g_m_s2": G, "length_m": length, "amplitude_rad": amplitude,
                               "pivot_px": pivot.tolist(), "motion": "linearized_pendulum"})


def _spring(path):
    fps, scale, mass, spring_mass, stiffness = 30, 400, 0.20, 0.030, 8.0
    effective_mass = mass + spring_mass / 3
    period = 2 * pi * sqrt(effective_mass / stiffness)
    t = np.arange(round(8 * period * fps)) / fps
    equilibrium_y, amplitude_m = 150, 0.065
    y = equilibrium_y + scale * amplitude_m * np.cos(2 * pi * t / period)
    return _record(path, _vertical_track(195, y), size=(390, 310), fps=fps, scale=scale,
                   measurements={"mass_kg": mass, "spring_mass_kg": spring_mass},
                   quantities={"stiffness_n_m": _quantity(stiffness, 0.02 * stiffness),
                               "period_s": _quantity(period, 0.01 * period)},
                   parameters={"mass_kg": mass, "spring_mass_kg": spring_mass,
                               "effective_mass_kg": effective_mass, "stiffness_n_m": stiffness,
                               "equilibrium_y_px": equilibrium_y, "amplitude_m": amplitude_m})


def _projectile(path, degraded):
    fps, scale, launch = 60, 450, 0.10
    t = np.arange(55) / fps
    flight_time = np.maximum(0, t - launch)
    vx, vy = (-1.75 if degraded else 1.70), 3.65
    origin = np.array([785 if degraded else 95, 430])
    x = vx * flight_time
    y = vy * flight_time - G / 2 * flight_time**2
    centers = (origin + scale * np.column_stack((x, -y)))[:, None, :]
    measurements = {"ruler": _ruler((130, 555), (670, 555), scale),
                    "ruler_axis": "horizontal", "launch_s": launch,
                    "start_s": launch, "end_s": len(t) / fps}
    tol_g, tol_speed, tol_angle = (0.15, 0.06, 2.5) if degraded else (0.05, 0.02, 0.8)
    quantities = {"g_m_s2": _quantity(G, tol_g),
                  "launch_speed_m_s": _quantity(hypot(vx, vy), tol_speed),
                  "launch_angle_deg": _quantity(degrees(atan2(vy, vx)), tol_angle)}
    return _record(path, centers, size=(880, 580), fps=fps, scale=scale,
                   measurements=measurements, quantities=quantities, seed=SEED + 1 if degraded else None,
                   parameters={"g_m_s2": G, "launch_s": launch, "end_s": len(t) / fps,
                               "vx_m_s": vx, "vy_m_s": vy, "launch_center_px": origin.tolist()})


def _atwood(path, degraded):
    fps, scale = 60, 450
    t = np.arange(53) / fps
    m1, m2, pulley_mass = (0.15, 0.23, 0.065) if degraded else (0.19, 0.14, 0.0)
    effective_mass = m1 + m2 + pulley_mass
    # При положительном движении первого груза вниз натяжение даёт знак m1 - m2.
    a = (m1 - m2) * G / effective_mass
    y1, y2 = (455, 85) if degraded else (85, 455)
    v1 = -0.07 if degraded else 0.09
    distance = v1 * t + a * t**2 / 2
    first = _vertical_track(215, y1 + scale * distance)
    second = _vertical_track(442, y2 - scale * distance)
    centers = np.concatenate((first, second), axis=1)
    measurements = {"ruler": _ruler((102, 65), (102, 470), scale),
                    "mass1_kg": m1, "mass2_kg": m2, "pulley_equivalent_mass_kg": pulley_mass}
    tol_a = 0.15 if degraded else 0.05
    quantities = {"acceleration_m_s2": _quantity(a, tol_a),
                  "g_m_s2": _quantity(G, tol_a * effective_mass / abs(m1 - m2))}
    return _record(path, centers, size=(574, 520), fps=fps, scale=scale,
                   measurements=measurements, quantities=quantities, seed=SEED + 2 if degraded else None,
                   radii=(12, 12), parameters={"mass1_kg": m1, "mass2_kg": m2,
                                               "pulley_equivalent_mass_kg": pulley_mass,
                                               "g_m_s2": G, "v1_down_m_s": v1,
                                               "initial_y_px": [y1, y2]})


def _collision(path, degraded):
    fps, scale, contact = 60, 440, 0.60
    t = np.arange(73) / fps
    tau = t - contact
    m1, m2 = (0.20, 0.27) if degraded else (0.17, 0.22)
    v1, v2 = (1.01, -0.29) if degraded else (0.83, -0.35)
    restitution = 0.68 if degraded else 0.76
    momentum_before = m1 * v1 + m2 * v2
    momentum_change = -0.26 * (m1 + m2) if degraded else 0.0
    momentum_after = momentum_before + momentum_change
    # Относительная скорость разлёта и заданный импульс после контакта.
    separation = restitution * (v1 - v2)
    v1_after = (momentum_after - m2 * separation) / (m1 + m2)
    v2_after = v1_after + separation
    x_contact, y_center, radius = 359, 154, 11.5
    x1 = x_contact - radius + scale * np.where(tau < 0, v1, v1_after) * tau
    x2 = x_contact + radius + scale * np.where(tau < 0, v2, v2_after) * tau
    y = np.full_like(t, y_center)
    centers = np.stack((np.column_stack((x1, y)), np.column_stack((x2, y))), axis=1)
    measurements = {"ruler": _ruler((90, 211), (618, 211), scale), "mass1_kg": m1, "mass2_kg": m2,
                    "before_s": [0.08, 0.47], "after_s": [0.73, 1.12]}
    tol_v = 0.05 if degraded else 0.02
    tol_e = 0.12 if degraded else 0.05
    tol_momentum = (m1 + m2) * tol_v
    quantities = {
        "velocity1_before_m_s": _quantity(v1, tol_v),
        "velocity2_before_m_s": _quantity(v2, tol_v),
        "velocity1_after_m_s": _quantity(v1_after, tol_v),
        "velocity2_after_m_s": _quantity(v2_after, tol_v),
        "restitution": _quantity(restitution, tol_e),
        "momentum_before_kg_m_s": _quantity(momentum_before, tol_momentum),
        "momentum_after_kg_m_s": _quantity(momentum_after, tol_momentum),
        "momentum_change_kg_m_s": _quantity(momentum_change, 2 * tol_momentum),
    }
    return _record(path, centers, size=(710, 280), fps=fps, scale=scale,
                   measurements=measurements, quantities=quantities, seed=SEED + 3 if degraded else None,
                   radii=(radius, radius), guides=(((50, 167), (654, 167)),),
                   parameters={"mass1_kg": m1, "mass2_kg": m2, "impact_s": contact,
                               "impact_center_px": [x_contact, y_center],
                               "before_s": measurements["before_s"], "after_s": measurements["after_s"],
                               "restitution": restitution,
                               "external_impulse_kg_m_s": momentum_change})


def _coupled(path, degraded=False, single_mode=False):
    fps, scale = 30, 450
    t = np.arange(12 * fps) / fps
    f_in, f_anti = 0.80, 1.05
    amplitude_in, amplitude_anti = 28, (0 if single_mode else 23)
    phase_in, phase_anti = 0.2, 1.1
    in_motion = amplitude_in * np.cos(2 * pi * f_in * t + phase_in)
    anti_motion = amplitude_anti * np.cos(2 * pi * f_anti * t + phase_anti)
    x1, x2 = in_motion + anti_motion, in_motion - anti_motion
    pivot_y, length_px = 40, 175
    pivot1_x, pivot2_x = 192, 436
    pickup1 = np.column_stack((pivot1_x + x1, pivot_y + np.sqrt(length_px**2 - x1**2)))
    pickup2 = np.column_stack((pivot2_x + x2, pivot_y + np.sqrt(length_px**2 - x2**2)))
    centers = np.stack((pickup1, pickup2), axis=1)

    def beat(fin, fanti):
        return 1 / (fanti - fin)

    def coupling(fin, fanti):
        return (fanti**2 - fin**2) / (fanti**2 + fin**2)

    rel = 0.01 if degraded else 0.005
    points = list(product((f_in * (1 - rel), f_in * (1 + rel)),
                          (f_anti * (1 - rel), f_anti * (1 + rel))))
    quantities = {
        "frequency_in_hz": _quantity(f_in, f_in * rel),
        "frequency_anti_hz": _quantity(f_anti, f_anti * rel),
    }
    for key, law in (("beat_period_s", beat), ("coupling", coupling)):
        value = law(f_in, f_anti)
        quantities[key] = _quantity(value, max(abs(law(*point) - value) for point in points))
    return _record(
        path, centers, size=(628, 272), fps=fps, scale=scale,
        measurements={}, quantities={} if single_mode else quantities,
        seed=SEED + 4 if degraded else None, status="needs_measurement" if single_mode else "ok",
        radii=(10, 10),
        guides=(((178, pivot_y), (207, pivot_y)), ((422, pivot_y), (451, pivot_y))),
        parameters={"frequency_in_hz": f_in, "frequency_anti_hz": f_anti,
                    "amplitude_in_px": amplitude_in, "amplitude_anti_px": amplitude_anti,
                    "phase_in_rad": phase_in, "phase_anti_rad": phase_anti, "length_px": length_px,
                    "pivots_px": [[pivot1_x, pivot_y], [pivot2_x, pivot_y]]},
    )


def _stokes(path, degraded=False, missing_diameter=False):
    fps, scale = 60, 12000
    t = np.arange(132) / fps
    diameter, sphere_density, fluid_density, vessel_width = 0.0025, 2400.0, 1000.0, 0.14
    viscosity = 0.48
    # Баланс веса, силы Архимеда и сопротивления Стокса после разгона.
    terminal_speed = (sphere_density - fluid_density) * G * diameter**2 / (18 * viscosity)
    reynolds = fluid_density * terminal_speed * diameter / viscosity
    # Решение уравнения dv/dt = (v_terminal − v) / tau при v(0) = 0.
    tau = sphere_density * diameter**2 / (18 * viscosity)
    y0 = 74
    y = y0 + scale * terminal_speed * (t + tau * np.expm1(-t / tau))
    measurements = {"ruler": _ruler((110, 82), (110, 382), scale),
                    "diameter_m": diameter, "sphere_density_kg_m3": sphere_density,
                    "fluid_density_kg_m3": fluid_density, "vessel_width_m": vessel_width,
                    "g_m_s2": G, "start_s": 0.30, "end_s": 2.20}
    physical = {key: value for key, value in measurements.items() if key != "ruler"}
    if missing_diameter:
        measurements.pop("diameter_m")
    rel = 0.05 if degraded else 0.02
    quantities = {
        "terminal_speed_m_s": _quantity(terminal_speed, terminal_speed * rel),
        "viscosity_pa_s": _quantity(viscosity, viscosity * rel),
        "reynolds": _quantity(reynolds, reynolds * ((1 + rel) / (1 - rel) - 1)),
    }
    return _record(path, _vertical_track(223, y), size=(420, 420), fps=fps, scale=scale,
                   measurements=measurements, quantities={} if missing_diameter else quantities,
                   seed=SEED + 5 if degraded else None, radii=(scale * diameter / 2,),
                   status="needs_measurement" if missing_diameter else "ok",
                   parameters={**physical, "viscosity_pa_s": viscosity, "reynolds": reynolds,
                               "relaxation_time_s": tau, "initial_y_px": y0})


def _inclines(inbox):
    raw = incline_reference.make_suite(inbox)
    measurements = json.loads((inbox / "measurements.json").read_text(encoding="utf-8"))
    references = {}
    for name, metadata in raw.items():
        references[name] = {**metadata, "status": "ok", "quantities": {
            "acceleration_m_s2": _quantity(metadata["a_m_s2"], metadata["a_tolerance_m_s2"]),
            "mu": _quantity(metadata["mu_k"], metadata["mu_tolerance"]),
        }}
    return measurements, references


def make_suite(inbox: Path) -> dict:
    """Создать MP4, measurements.json и reference.json с ключами по имени файла."""
    inbox.mkdir(parents=True, exist_ok=True)
    measurements, reference = _inclines(inbox)
    cases = (
        ("fall_clean", _fall, {}),
        ("bounce_clean", _bounce, {}),
        ("pendulum_clean", _pendulum, {}),
        ("spring_clean", _spring, {}),
        ("projectile_clean_right", _projectile, {"degraded": False}),
        ("projectile_degraded_left", _projectile, {"degraded": True}),
        ("atwood_clean_down", _atwood, {"degraded": False}),
        ("atwood_degraded_up", _atwood, {"degraded": True}),
        ("collision_clean", _collision, {"degraded": False}),
        ("collision_degraded_loss", _collision, {"degraded": True}),
        ("coupled_clean", _coupled, {}),
        ("coupled_degraded", _coupled, {"degraded": True}),
        ("coupled_single_mode", _coupled, {"single_mode": True}),
        ("stokes_clean", _stokes, {}),
        ("stokes_degraded", _stokes, {"degraded": True}),
        ("stokes_missing_diameter", _stokes, {"missing_diameter": True}),
    )
    for stem, generate, options in cases:
        name = f"{stem}.mp4"
        measurements[name], reference[name] = generate(inbox / name, **options)
    damaged = "fall_damaged.mp4"
    (inbox / damaged).write_bytes(b"synthetic unreadable video for batch QA\n")
    measurements[damaged] = {"model": "fall", "ruler": measurements["fall_clean.mp4"]["ruler"]}
    reference[damaged] = {"status": "error", "quantities": {}, "parameters": {"damage": "invalid_mp4"}}
    for filename, values in (("measurements.json", measurements), ("reference.json", reference)):
        (inbox / filename).write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    return reference


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    reference = make_suite(args.outdir)
    print(f"Файлов видео: {len(reference)}. Эталон: {args.outdir / 'reference.json'}")
