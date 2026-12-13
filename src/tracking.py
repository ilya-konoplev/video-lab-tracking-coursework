"""Трекинг — прогон детектора по всему видео в трек (DataFrame/CSV).

Сбои детекции не роняют процесс: если мяч не найден, в строку пишем NaN
(так требует PLAN этап 3). Предыдущая находка передаётся детектору как
подсказка для выбора ближайшего кандидата.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.detector import Detector
from src.video_io import VideoReader

COLUMNS = ["frame", "t", "x_px", "y_px", "radius_px", "confidence"]


def track(reader: VideoReader, detector: Detector) -> pd.DataFrame:
    return track_objects(reader.frames(), {"ball": detector})["ball"]


def track_objects(frames, detectors: dict[str, Detector]) -> dict[str, pd.DataFrame]:
    """Треки нескольких объектов по одним кадрам с общей осью времени."""
    rows = {name: [] for name in detectors}
    previous = dict.fromkeys(detectors)
    for idx, t, frame in frames:
        for name, detector in detectors.items():
            det = detector.detect(frame, prev=previous[name])
            if det is None:
                rows[name].append((idx, t, np.nan, np.nan, np.nan, 0.0))
            else:
                rows[name].append((idx, t, det.cx, det.cy, det.radius, det.confidence))
                previous[name] = det
    return {name: pd.DataFrame(points, columns=COLUMNS) for name, points in rows.items()}


def save_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)
