"""Независимый эталон для эксперимента с цветом и сопровождением мяча.

Положение и события следуют из заданных параметров движения. Изображения
строятся после вычисления координат и не меняют физический эталон.
Генератор не импортирует детекторы и физические функции проекта.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, sqrt
from pathlib import Path

import cv2
import numpy as np


SCENARIOS = (
    "clean", "low_saturation", "blur", "distractor", "identity_loss",
    "release_occlusion", "partial_release", "contact_occlusion", "apex_occlusion", "exit_frame",
    "camera_motion", "hard_negative",
)
WIDTH, HEIGHT = 384, 320


@dataclass(frozen=True)
class SyntheticClip:
    frames: list[np.ndarray]
    fps: float
    center_px: np.ndarray
    radius_px: float
    visible: np.ndarray
    absent: np.ndarray
    distractor_px: np.ndarray
    release_s: float
    contact1_s: float
    contact2_s: float
    apex1_s: float
    scale_px_per_m: float
    g_m_s2: float
    restitution: float
    height_drop_m: float
    height_bounce_m: float
    camera_motion: bool


@dataclass(frozen=True)
class Flight:
    x: float
    y: float
    drop_px: float
    scale_px_per_m: float
    g_m_s2: float
    restitution: float
    release_s: float

    @property
    def time_to_contact_s(self):
        return sqrt(2 * self.drop_px / (self.g_m_s2 * self.scale_px_per_m))

    @property
    def contact1_s(self):
        return self.release_s + self.time_to_contact_s

    @property
    def apex1_s(self):
        return self.contact1_s + self.time_to_contact_s * self.restitution

    @property
    def contact2_s(self):
        return self.contact1_s + 2 * self.time_to_contact_s * self.restitution

    def centers(self, times):
        """Центр в координатах неподвижной камеры, экранная ось y вниз."""
        acceleration = self.scale_px_per_m * self.g_m_s2
        fall_t = np.clip(times - self.release_s, 0, self.time_to_contact_s)
        bounce_t = np.clip(times - self.contact1_s, 0, self.contact2_s - self.contact1_s)
        bounce_speed = acceleration * self.time_to_contact_s * self.restitution
        y = self.y + acceleration * fall_t**2 / 2
        y += acceleration * bounce_t**2 / 2 - bounce_speed * bounce_t
        roll_t = np.maximum(0, times - self.contact2_s)
        x = self.x + 36 * bounce_t + 9 * (1 - np.exp(-5 * roll_t))
        return np.column_stack((x, y))


def _texture(radius, *, pale=False, decoy=False):
    size = int(ceil(radius)) + 2
    axis = np.arange(-size, size + 1, dtype=np.float32)
    x, y = np.meshgrid(axis / radius, axis / radius)
    z = np.sqrt(np.maximum(0, 1 - x**2 - y**2))
    edge = np.hypot(x, y)
    alpha = np.clip((1 - edge) * radius + .5, 0, 1)
    if pale:
        base = np.array([161, 185, 176])
    elif decoy:
        base = np.array([61, 190, 170])
    else:
        base = np.array([48, 203, 172])
    light = 0.81 + .22 * z - .12 * (x + .55 * y)
    seam_axis = x + .24 * y**2 if decoy else y - .38 * x**2
    seam = 35 * np.exp(-((seam_axis + .23) / .12)**2)
    flecks = 4 * (np.sin(34 * x + 23 * y) + np.cos(29 * x - 31 * y))
    color = base[None, None, :] * light[:, :, None]
    color += (seam + flecks)[:, :, None]
    return np.dstack((color * alpha[:, :, None], alpha)).astype(np.float32)


def _paint(frame, sprite, point, weight=1.):
    x, y = point
    size = sprite.shape[0] // 2
    x0, y0 = int(np.floor(x)) - size, int(np.floor(y)) - size
    margin = 1
    shift = np.float32([[1, 0, x % 1 + margin], [0, 1, y % 1 + margin]])
    extent = sprite.shape[0] + 2 * margin
    shifted = cv2.warpAffine(sprite, shift, (extent, extent))
    x0, y0 = x0 - margin, y0 - margin
    left, top = max(x0, 0), max(y0, 0)
    right, bottom = min(x0 + extent, WIDTH), min(y0 + extent, HEIGHT)
    if left >= right or top >= bottom:
        return
    foreground = shifted[top - y0:bottom - y0, left - x0:right - x0]
    section = frame[top:bottom, left:right]
    section += weight * (foreground[:, :, :3] - section * foreground[:, :, 3:])


def _background(rng, floor_y):
    coarse_noise = cv2.resize(rng.normal(0, 2.7, (12, 14)), (WIDTH, HEIGHT),
                              interpolation=cv2.INTER_CUBIC)
    gradient = 16 * np.linspace(0, 1, WIDTH)
    intensity = np.full((HEIGHT, WIDTH), 94.) + gradient + coarse_noise
    frame = np.repeat(intensity[:, :, None], 3, axis=2).astype(np.float32)
    for _ in range(35):
        x, y = rng.integers([0, 0], [WIDTH, HEIGHT])
        tone = float(rng.uniform(83, 106))
        cv2.ellipse(frame, (int(x), int(y)), (3, 1), 32, 0, 360,
                    (tone, tone, tone), -1)
    if 0 < floor_y < HEIGHT:
        floor = int(floor_y)
        frame[floor:] *= .71
        frame[floor:floor + 2] *= .8
    return frame


def _decoy_centers(scenario, path, times):
    if scenario == "hard_negative":
        # Другой похожий объект даёт правдоподобные события без заданной цели.
        return path.centers(times) + np.array([-37., 0.])
    distractor = np.full((len(times), 2), np.nan)
    if scenario in {"distractor", "identity_loss"}:
        # Движущаяся приманка появляется рядом с поздним отрезком падения.
        dt = times - (path.contact1_s - .11)
        shown = dt >= 0
        distractor[shown, 0] = path.x + 26 - 162 * dt[shown]
        distractor[shown, 1] = path.y + .68 * path.drop_px + 65 * dt[shown]
        distractor[distractor[:, 0] < -20] = np.nan
    return distractor


def make_clip(scenario: str, seed: int, *, fps: float = 60) -> SyntheticClip:
    """Детерминированные кадры BGR и независимая истина для всех кадров.

    ``visible`` отмечает различимый контур целиком. ``absent`` означает, что
    мяч не изобразился вовсе. Остальные кадры имеют частичную видимость.
    Метки событий сохраняются для скрытого объекта, когда он существует.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Неизвестный сценарий: {scenario}")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Частота кадров должна быть положительной")
    rng = np.random.default_rng(seed)
    scale = float(rng.uniform(199, 224))
    height = float(rng.uniform(.73, .85))
    radius = float(rng.uniform(11, 13))
    flight = Flight(float(rng.uniform(160, 185)), float(rng.uniform(62, 76)),
                    height * scale, scale, float(rng.uniform(9.74, 9.87)),
                    float(rng.uniform(.57, .70)), float(rng.uniform(.227, .304)))
    if scenario == "exit_frame":
        # Статичное кадрирование скрывает поверхность и оба контакта.
        flight = Flight(flight.x, HEIGHT - flight.drop_px + 28, flight.drop_px,
                        scale, flight.g_m_s2, flight.restitution, flight.release_s)
    times = np.arange(int(ceil((flight.contact2_s + .29) * fps))) / fps
    centers = flight.centers(times)
    distractor = _decoy_centers(scenario, flight, times)
    camera = np.zeros_like(centers)
    if scenario == "camera_motion":
        sign = rng.choice([-1., 1.])
        camera[:, 0] = sign * 11 * np.sin(2 * np.pi * 1.7 * times)
        camera[:, 1] = 18 * np.sin(2 * np.pi * 2.1 * times)
    shown_centers = centers + camera
    absent = ((shown_centers[:, 0] < -radius) | (shown_centers[:, 1] < -radius)
              | (shown_centers[:, 0] >= WIDTH + radius)
              | (shown_centers[:, 1] >= HEIGHT + radius))
    visible = ((shown_centers[:, 0] >= radius) & (shown_centers[:, 1] >= radius)
               & (shown_centers[:, 0] < WIDTH - radius)
               & (shown_centers[:, 1] < HEIGHT - radius))
    hidden = np.zeros(len(times), dtype=bool)
    if scenario == "release_occlusion":
        hidden = np.abs(times - flight.release_s) < .078
    elif scenario == "contact_occlusion":
        hidden = np.abs(times - flight.contact1_s) < .073
    elif scenario == "apex_occlusion":
        hidden = np.abs(times - flight.apex1_s) < .062
    elif scenario == "identity_loss":
        hidden = times >= flight.contact1_s - .11
    elif scenario == "hard_negative":
        hidden[:] = True

    partial_release = ((scenario == "partial_release")
                       & (np.abs(times - flight.release_s) < .078))
    absent |= hidden
    covering = np.linalg.norm(distractor - centers, axis=1) < radius * 2.05
    visible &= ~(absent | covering | partial_release)
    occluder = None
    if scenario.endswith("occlusion") and np.any(hidden):
        # Непрозрачная полоса остаётся на одном месте во всех закрытых кадрах.
        margin = ceil(radius) + 5
        left, top = np.floor(centers[hidden].min(axis=0)).astype(int) - margin
        right, bottom = np.ceil(centers[hidden].max(axis=0)).astype(int) + margin
        occluder = ((left, top), (right, bottom))
    background = _background(rng, flight.y + flight.drop_px + radius)
    target_sprite = _texture(radius, pale=scenario == "low_saturation")
    decoy_sprite = _texture(radius * 1.05, decoy=True)
    frames = []
    for i, t in enumerate(times):
        scene = background.copy()
        if not hidden[i] or occluder is not None:
            if scenario == "blur":
                # Экспозиция центрирована на отметке времени и короче кадра.
                samples = t + np.linspace(-.46, .46, 7) / fps
                foreground = np.zeros_like(scene)
                for point in flight.centers(samples):
                    exposure = background.copy()
                    _paint(exposure, target_sprite, point)
                    foreground += exposure / len(samples)
                scene = cv2.GaussianBlur(foreground, (0, 0), 1.2)
            else:
                _paint(scene, target_sprite, centers[i])
        if np.isfinite(distractor[i]).all():
            _paint(scene, decoy_sprite, distractor[i])
        if hidden[i] and occluder is not None:
            cv2.rectangle(scene, *occluder, (76., 111., 152.), -1)
        if partial_release[i]:
            # Пятно закрывает правую часть контура, левая дуга остаётся видимой.
            x0, y0 = round(flight.x), round(flight.y)
            cv2.rectangle(scene, (x0, round(y0 - 2 * radius)),
                          (round(x0 + 1.5 * radius), round(y0 + 1.7 * radius)),
                          (76., 111., 152.), -1)
        if scenario == "camera_motion":
            dx, dy = camera[i]
            affine = np.float32([[1, 0, dx], [0, 1, dy]])
            scene = cv2.warpAffine(scene, affine, (WIDTH, HEIGHT),
                                   borderMode=cv2.BORDER_REFLECT)
        noise = rng.normal(0, 1.3, (HEIGHT, WIDTH, 1)).astype(np.float32)
        frames.append(np.rint(scene + noise).clip(0, 255).astype(np.uint8))

    if scenario == "hard_negative":
        shown_centers[:] = np.nan
        release = contact1 = contact2 = apex = gravity = restitution = height = np.nan
    else:
        release, contact1, contact2 = flight.release_s, flight.contact1_s, flight.contact2_s
        apex, gravity, restitution = flight.apex1_s, flight.g_m_s2, flight.restitution
    return SyntheticClip(frames, float(fps), shown_centers, radius, visible, absent,
                         distractor + camera, release, contact1, contact2, apex,
                         scale, gravity, restitution, height, height * restitution**2,
                         scenario == "camera_motion")


def write_video(clip: SyntheticClip, path: str | Path):
    """Сохранить синтетику MP4 для отдельной проверки кодирования и чтения."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             clip.fps, (WIDTH, HEIGHT))
    try:
        if not writer.isOpened():
            raise OSError(f"Не удалось открыть синтетический клип {path}")
        for frame in clip.frames:
            writer.write(frame)
    finally:
        writer.release()
