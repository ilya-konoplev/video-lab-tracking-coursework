"""video_io — единая точка чтения видео для всего пайплайна.

Знает про ловушку слоу-мо: видео, снятые на 240 fps, iPhone «запекает» в 30-fps
таймлайн воспроизведения. `CAP_PROP_FPS` тогда вернёт 30 — это частота
воспроизведения, а не съёмки. Для таких файлов реальную частоту задаём вручную
(`fps_override`), иначе тайминги и физика уедут в (240/30)^2 = 64 раза.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float           # реальная частота (используется в расчётах)
    container_fps: float  # что записано в контейнере (может врать на слоу-мо)
    n_frames: int


class VideoReader:
    """Открывает видео и отдаёт кадры с таймстемпами.

    fps_override — задать реальную частоту (нужно для слоу-мо 240 fps).
    """

    def __init__(self, path: str, fps_override: float | None = None):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise IOError(f"Не удалось открыть видео: {path}")
        self.container_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps_override) if fps_override else self.container_fps
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    @property
    def info(self) -> VideoInfo:
        return VideoInfo(self.path, self.width, self.height, self.fps,
                         self.container_fps, self.n_frames)

    def frames(self):
        """Итератор (idx, t_seconds, frame_bgr).

        Время берём по РЕАЛЬНОЙ частоте: t = idx / fps. Для слоу-мо это даёт
        реальное время события, а не растянутое время воспроизведения.
        """
        idx = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            yield idx, idx / self.fps, frame
            idx += 1

    def release(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
