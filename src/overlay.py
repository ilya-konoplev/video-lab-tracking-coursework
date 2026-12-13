"""Отладочный оверлей: видео с наложенным центром мяча и следом траектории.

Красная обводка — найденный мяч, жёлтая точка — центр, синяя линия — след.
Оверлей уменьшается по ширине (по умолчанию 720 px), чтобы файл был лёгким.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from src.video_io import VideoReader


def render_overlay(reader: VideoReader, df: pd.DataFrame, out_path: str,
                   out_width: int = 720, playback_fps: float | None = None) -> None:
    # По умолчанию пишем с частотой ВОСПРОИЗВЕДЕНИЯ исходника (container_fps),
    # чтобы оверлей играл с той же скоростью, что и оригинал: реальные 60 fps —
    # в реальном времени, слоу-мо (контейнер 30) — как слоу-мо.
    fps = playback_fps if playback_fps else reader.container_fps
    scale = out_width / reader.width
    ow, oh = int(reader.width * scale), int(reader.height * scale)
    writer = cv2.VideoWriter(
        out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))

    trail: list[tuple[float, float]] = []
    for idx, _t, frame in reader.frames():
        row = df.iloc[idx]
        vis = cv2.resize(frame, (ow, oh))
        has = not np.isnan(row.x_px)
        if has:
            trail.append((row.x_px * scale, row.y_px * scale))
        if len(trail) > 1:
            cv2.polylines(vis, [np.array(trail, np.int32)], False, (255, 0, 0), 2)
        if has:
            p = (int(row.x_px * scale), int(row.y_px * scale))
            cv2.circle(vis, p, max(3, int(row.radius_px * scale)), (0, 0, 255), 2)
            cv2.circle(vis, p, 3, (0, 255, 255), -1)
            status = f"r={row.radius_px:.0f}px conf={row.confidence:.2f}"
        else:
            status = "NOT found"
        cv2.putText(vis, f"frame {idx}  {status}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(vis)
    writer.release()
