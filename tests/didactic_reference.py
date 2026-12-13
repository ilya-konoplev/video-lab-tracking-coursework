"""Синтетические записи учебных сценариев и независимые эталоны.

Аргументы задают точные позиции и события. Трекинг в генерации не участвует.
"""
from math import cos, pi, sin, sqrt
from pathlib import Path
import tempfile

import cv2
import numpy as np


G = 9.81
FALL_DURATION = 0.4
FALL_HEIGHT = G * FALL_DURATION**2 / 2
SCALE_PX_M = 320
SURFACE_Y = 366
BALL_RADIUS = 12
RULER = {"points_px": [[30, 30], [30, 350]], "length_m": 1.0,
         "length_unc_m": .001, "click_unc_px": .5}
BALL_COLOR = (35, 229, 182)
PIVOT_COLOR = (230, 35, 10)


def _encode(frames, *, fps, size):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "record.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            raise OSError("Не удалось записать тестовый MP4.")
        try:
            for frame in frames:
                writer.write(frame)
        finally:
            writer.release()
        return path.read_bytes()


def fall_record(index=0, *, height=FALL_HEIGHT, restitution=0, hide_apex=False, fps=60):
    """Мяч удерживается перед сбросом и виден после последнего касания."""
    release = .24 + index * .003
    fall_time = sqrt(2 * height / G)
    impact = release + fall_time
    contacts = [impact]
    if restitution:
        for i in range(1, 4):
            contacts.append(contacts[-1] + 2 * fall_time * restitution**i)

    def frames():
        for i in range(round((contacts[-1] + .24) * fps)):
            time = i / fps
            y_m = height - G * max(0, time - release)**2 / 2 if time < impact else 0
            visible = True
            for rebound_index, (start, stop) in enumerate(zip(contacts, contacts[1:])):
                if start <= time < stop:
                    # Нули высоты известны точно, вершина на середине интервала.
                    y_m = G * (time - start) * (stop - time) / 2
                    if hide_apex and rebound_index == 0 and abs(time - (start + stop) / 2) < .105:
                        visible = False
                    break
            frame = np.full((406, 320, 3), 43, dtype=np.uint8)
            cv2.line(frame, (12, SURFACE_Y + BALL_RADIUS), (305, SURFACE_Y + BALL_RADIUS), (95, 95, 95), 1)
            if visible:
                cv2.circle(frame, (165 + index, round(SURFACE_Y - y_m * SCALE_PX_M)),
                           BALL_RADIUS, BALL_COLOR, -1, cv2.LINE_AA)
            yield frame

    return _encode(frames(), fps=fps, size=(320, 406))


def pendulum_record(period, index=0, *, cycles=11, fps=30):
    def frames():
        for i in range(round((cycles * period + .2) * fps)):
            theta = .075 * cos(2 * pi * i / fps / period)
            pivot = (200 + index, 30)
            bob = (round(pivot[0] + 315 * sin(theta)), round(pivot[1] + 315 * cos(theta)))
            frame = np.full((380, 404, 3), 43, dtype=np.uint8)
            cv2.circle(frame, pivot, 9, PIVOT_COLOR, -1, cv2.LINE_AA)
            cv2.circle(frame, bob, 11, BALL_COLOR, -1, cv2.LINE_AA)
            yield frame

    return _encode(frames(), fps=fps, size=(404, 380))
