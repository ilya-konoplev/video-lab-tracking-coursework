"""Воспроизводимые видео и независимый эталон опыта с наклонной плоскостью."""
from __future__ import annotations

import argparse
import json
from math import cos, radians, sin
from pathlib import Path

import cv2
import numpy as np

ANGLE_DEG = 25.0
G_M_S2 = 9.81
CAPTURE_FPS = 60
LAST_FRAME = 48
WIDTH, HEIGHT = 768, 432
SCALE_PX_PER_M = 650.0
RULER_LENGTH_M = 0.9
MARKER_BGR = np.array([35, 229, 182])
DEGRADED_SEED = 20261203
MISSING_FRAMES = (8, 9, 10, 23, 24, 35, 42)
JITTER_STD_PX = 1.0
SMEAR_WIDTH_PX = 6


def _draw_ruler(frame, ruler_start, downhill, downward_normal):
    ruler_end = ruler_start + RULER_LENGTH_M * SCALE_PX_PER_M * downhill
    cv2.line(frame, tuple(np.rint(ruler_start).astype(int)),
             tuple(np.rint(ruler_end).astype(int)), (151, 151, 151), 2)
    for distance_m in np.linspace(0, RULER_LENGTH_M, 10):
        tick = ruler_start + distance_m * SCALE_PX_PER_M * downhill
        tick_tip = tick + 9 * downward_normal
        cv2.line(frame, tuple(np.rint(tick).astype(int)),
                 tuple(np.rint(tick_tip).astype(int)), (180, 180, 180), 2)
    return ruler_end


def _draw_marker(frame, center, downhill, downward_normal, smear_width_px):
    corners = np.array([
        center - 11 * downhill - 7 * downward_normal,
        center + 11 * downhill - 7 * downward_normal,
        center + 11 * downhill + 7 * downward_normal,
        center - 11 * downhill + 7 * downward_normal,
    ])
    # Усредняем изображения симметрично вокруг положения в момент кадра.
    half_smear = smear_width_px // 2
    smear_offsets = range(-half_smear, half_smear + 1)
    coverage = np.zeros(frame.shape[:2], dtype=np.uint8)
    for offset in smear_offsets:
        mask = np.zeros_like(coverage)
        vertices = np.rint(16 * (corners + offset * downhill)).astype(np.int32)
        cv2.fillConvexPoly(mask, vertices, 1, shift=4)
        coverage += mask
    rows, columns = np.nonzero(coverage)
    alpha = coverage[rows, columns, None] / len(smear_offsets)
    background = frame[rows, columns]
    frame[rows, columns] = np.rint(background + alpha * (MARKER_BGR - background))


def _make_case(path: Path, a_m_s2: float, v0_m_s: float, *, direction: int,
               degraded: bool = False) -> tuple[dict, dict]:
    angle_rad = radians(ANGLE_DEG)
    downhill = np.array([direction * cos(angle_rad), sin(angle_rad)])
    downward_normal = np.array([-direction * sin(angle_rad), cos(angle_rad)])
    start = np.array([WIDTH / 2 - direction * 252, 98])
    background = np.full((HEIGHT, WIDTH, 3), 52, dtype=np.uint8)
    contact = start + 9 * downward_normal
    surface_start = contact - 40 * downhill
    surface_end = contact + 615 * downhill
    cv2.line(background, tuple(np.rint(surface_start).astype(int)),
             tuple(np.rint(surface_end).astype(int)), (117, 117, 117), 2)
    ruler_start = start - 28 * downhill + 42 * downward_normal
    ruler_end = _draw_ruler(background, ruler_start, downhill, downward_normal)

    frame_count = LAST_FRAME + 1
    missing_frames = MISSING_FRAMES if degraded else ()
    seed = DEGRADED_SEED if degraded else None
    smear_width_px = SMEAR_WIDTH_PX if degraded else 0
    jitter_std_px = JITTER_STD_PX if degraded else 0.0
    jitter = np.zeros((frame_count, 2))
    if degraded:
        visible_frames = [i for i in range(frame_count) if i not in missing_frames]
        rng = np.random.default_rng(seed)
        offsets = rng.normal(0.0, jitter_std_px, (len(visible_frames), 2))
        jitter[visible_frames] = offsets - offsets.mean(axis=0)

    container_fps = 30 if degraded else CAPTURE_FPS
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             container_fps, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise OSError(f"Не удалось записать {path}")
    try:
        for frame_index in range(frame_count):
            frame = background.copy()
            if frame_index not in missing_frames:
                t_s = frame_index / CAPTURE_FPS
                s_m = v0_m_s * t_s + 0.5 * a_m_s2 * t_s**2
                center = start + s_m * SCALE_PX_PER_M * downhill + jitter[frame_index]
                _draw_marker(frame, center, downhill, downward_normal, smear_width_px)
            writer.write(frame)
    finally:
        writer.release()

    measurements = {
        "ruler": {
            "points_px": [ruler_start.tolist(), ruler_end.tolist()],
            "length_m": RULER_LENGTH_M,
        },
        "angle_deg": ANGLE_DEG,
        "g_m_s2": G_M_S2,
    }
    if degraded:
        measurements["ruler"].update(length_unc_m=0.001, click_unc_px=0.5)
        measurements.update(fps=CAPTURE_FPS, fps_rel_unc=0.002,
                            angle_unc_deg=0.2, g_unc_m_s2=0.01)

    # Из второго закона Ньютона вдоль плоскости при скольжении вниз.
    mu_k = (G_M_S2 * sin(angle_rad) - a_m_s2) / (G_M_S2 * cos(angle_rad))
    reference = {
        "a_m_s2": a_m_s2,
        "mu_k": mu_k,
        "v0_m_s": v0_m_s,
        "angle_deg": ANGLE_DEG,
        "g_m_s2": G_M_S2,
        "scale_px_per_m": SCALE_PX_PER_M,
        "capture_fps": CAPTURE_FPS,
        "container_fps": container_fps,
        "width_px": WIDTH,
        "height_px": HEIGHT,
        "frames": frame_count,
        "missing_frames": list(missing_frames),
        "seed": seed,
        "jitter_std_px": jitter_std_px,
        "smear_width_px": smear_width_px,
        "a_tolerance_m_s2": 0.15 if degraded else 0.04,
        "mu_tolerance": 0.02 if degraded else 0.005,
    }
    return measurements, reference


def make_suite(inbox: Path) -> dict:
    """Создать ролики, замеры и эталон, индексированные именем видео."""
    inbox.mkdir(parents=True, exist_ok=True)
    cases = (
        ("incline_clean_accelerating.mp4", 1.5, 0.2, 1, False),
        ("incline_clean_decelerating.mp4", -0.8, 1.1, -1, False),
        ("incline_degraded.mp4", 1.5, 0.2, 1, True),
    )
    measurements, reference = {}, {}
    for name, a_m_s2, v0_m_s, direction, degraded in cases:
        measurements[name], reference[name] = _make_case(
            inbox / name, a_m_s2, v0_m_s, direction=direction, degraded=degraded,
        )
    for filename, values in (("measurements.json", measurements), ("reference.json", reference)):
        (inbox / filename).write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    return reference


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("data/results/synthetic-incline/videos"))
    args = parser.parse_args()
    reference = make_suite(args.outdir)
    print(f"Создано роликов: {len(reference)}. Эталон: {args.outdir / 'reference.json'}")
