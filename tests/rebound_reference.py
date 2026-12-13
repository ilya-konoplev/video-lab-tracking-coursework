"""Независимый эталон падения и разных вариантов после первого отскока."""
from dataclasses import dataclass
from math import ceil, sqrt

import cv2
import numpy as np
import pandas as pd

G = 9.79
HEIGHT = .657
PIXELS_PER_METER = 530
FLOOR_CENTER_PX = 391.0
BALL_RADIUS_PX = 13
RULER = {"points_px": [[32, 50], [32, 421]], "length_m": .7,
         "length_unc_m": .001, "click_unc_px": .5}


@dataclass(frozen=True)
class ReboundReference:
    fps: int = 120
    contact_phase: float = .85
    terminal_phase: float | None = None
    restitution: float = .63
    next_restitution: float = .47

    @property
    def fall_time(self):
        return sqrt(2 * HEIGHT / G)

    @property
    def first_contact(self):
        earliest_contact = .27 + self.fall_time
        if self.terminal_phase is None:
            return (ceil(earliest_contact * self.fps) + self.contact_phase) / self.fps
        rebound_duration = 2 * self.restitution * self.fall_time
        terminal_frame = ceil((earliest_contact + rebound_duration) * self.fps)
        return (terminal_frame + self.terminal_phase) / self.fps - rebound_duration

    @property
    def release(self):
        return self.first_contact - self.fall_time

    @property
    def first_rebound_height(self):
        return HEIGHT * self.restitution**2

    @property
    def apex(self):
        return self.first_contact + self.restitution * self.fall_time

    @property
    def second_contact(self):
        return 2 * self.apex - self.first_contact

    @property
    def third_contact(self):
        return self.second_contact + 2 * self.restitution * self.next_restitution * self.fall_time

    def height(self, time):
        """Кусочные аналитические высоты центра над уровнем касания."""
        if time <= self.release:
            return HEIGHT
        if time < self.first_contact:
            return HEIGHT - G * (time - self.release)**2 / 2
        if time < self.second_contact and self.restitution:
            return G * (time - self.first_contact) * (self.second_contact - time) / 2
        if time < self.third_contact and self.next_restitution:
            return G * (time - self.second_contact) * (self.third_contact - time) / 2
        return 0.

    def track(self, *, end_s=None, noise_px=0., missing=()):
        """Сэмплировать эталон без кода трекинга и физического ядра."""
        end_s = self.third_contact + .24 if end_s is None else end_s
        frame = np.arange(ceil(end_s * self.fps))
        time = frame / self.fps
        height = np.fromiter((self.height(t) for t in time), dtype=float, count=len(time))
        y = FLOOR_CENTER_PX - PIXELS_PER_METER * height
        if noise_px:
            y += np.random.default_rng(59174).normal(0, noise_px, len(time))
        t_visible = np.ones(len(frame), dtype=bool)
        for event, halfwidth in missing:
            t_visible &= np.abs(time - event) > halfwidth
        return pd.DataFrame({
            "frame": frame,
            "t": time,
            "x_px": np.where(t_visible, 119.25, np.nan),
            "y_px": np.where(t_visible, y, np.nan),
            "radius_px": np.where(t_visible, BALL_RADIUS_PX, np.nan),
            "confidence": t_visible.astype(float),
        })

    def write_video(self, path, *, distractor_offset_px=None, approach_at_s=None,
                    distractor_start_s=0., hide_target=False, target_stop_s=None, **track_options):
        """Оцифровать эталон в MP4 для проверки от декодирования до высоты."""
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 self.fps, (240, 448))
        if not writer.isOpened():
            raise OSError("Не удалось создать независимый MP4")
        try:
            for row in self.track(**track_options).itertuples(index=False):
                frame = np.full((448, 240, 3), 49, dtype=np.uint8)
                floor = round(FLOOR_CENTER_PX) + BALL_RADIUS_PX + 1
                frame[floor:floor + 4] = 100
                color = (38, 228, 181)
                target_present = not hide_target and (target_stop_s is None or row.t < target_stop_s)
                if np.isfinite(row.y_px) and target_present:
                    cv2.circle(frame, (round(row.x_px), round(row.y_px)), BALL_RADIUS_PX, color, -1)
                if distractor_offset_px is not None and row.t >= distractor_start_s:
                    offset = distractor_offset_px
                    if approach_at_s is not None:
                        # Независимый похожий мяч сближается в окрестности
                        # контакта, мешает выделить исходный круг и снова уходит.
                        separation = min(1., abs(row.t - approach_at_s) / .16)
                        offset = 15 + separation * (offset - 15)
                    y = FLOOR_CENTER_PX - PIXELS_PER_METER * self.height(row.t)
                    cv2.circle(frame, (round(119.25 + offset), round(y)), BALL_RADIUS_PX, color, -1)
                writer.write(frame)
        finally:
            writer.release()
