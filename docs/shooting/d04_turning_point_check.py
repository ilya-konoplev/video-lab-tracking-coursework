"""Период D04 по левым разворотам видимого груза на натурных записях 09.12."""

from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from scipy.signal import find_peaks


LEFT, TOP, WIDTH, HEIGHT = 360, 1300, 156, 70


def read_window(path):
    """Читает область в повёрнутом кадре и PTS в порядке показа."""
    pts = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets",
         "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)],
        text=True,
    )
    t = np.sort([float(line.split(",")[0]) for line in pts.splitlines() if line])
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-threads", "4", "-i", str(path), "-an", "-vf",
         f"crop={WIDTH}:{HEIGHT}:{LEFT}:{TOP},format=gray", "-fps_mode",
         "passthrough", "-f", "rawvideo", "-threads", "1", "-"],
    )
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, HEIGHT, WIDTH)
    if len(frames) != len(t):
        raise ValueError(f"{path.name}: число кадров и временных отметок различается")
    return t, frames


def locate_bob(frames):
    background = np.median(frames[400:1800:4], axis=0).astype(np.uint8)
    position = np.full(len(frames), np.nan)
    for index, frame in enumerate(frames):
        mask = np.uint8(cv2.subtract(background, frame) > 58)
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        area = stats[:, cv2.CC_STAT_AREA]
        width = stats[:, cv2.CC_STAT_WIDTH]
        height = stats[:, cv2.CC_STAT_HEIGHT]
        candidates = np.flatnonzero(
            (area > 650) & (area < 2800) & (width > 20) & (height > 18)
        )
        if len(candidates):
            largest = candidates[np.argmax(area[candidates])]
            position[index] = centers[largest, 0] + LEFT
    return position


def turning_point_times(t, position):
    # Левый разворот виден вне датчика. Пропуски координат не интерполируются.
    signal = np.where(position < 460, -position, -800)
    peaks, _ = find_peaks(signal, distance=58, prominence=35)
    peaks = peaks[(t[peaks] >= 6) & (t[peaks] < 32.5)]
    turns = []
    for peak in peaks:
        local = slice(peak - 4, peak + 5)
        local_x = position[local]
        visible = np.isfinite(local_x)
        if visible.sum() < 6:
            raise ValueError(f"Разворот около кадра {peak}: груз виден недостаточно долго")
        a, b, _ = np.polyfit(t[local][visible] - t[peak], local_x[visible], 2)
        if a <= 0 or abs(b / (2 * a)) > 0.05:
            raise ValueError(f"Не удалось локализовать левый разворот около кадра {peak}")
        turns.append(t[peak] - b / (2 * a))
    turns = np.array(turns)
    if len(turns) < 3 or np.any((np.diff(turns) <= 1.1) | (np.diff(turns) >= 1.7)):
        raise ValueError("Последовательность разворотов требует проверки")
    return turns


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        video = Path(argument)
        t, frames = read_window(video)
        turns = turning_point_times(t, locate_bob(frames))
        indices = np.arange(len(turns))
        fit = np.polyfit(indices, turns, 1)
        rms = np.sqrt(np.mean((turns - np.polyval(fit, indices)) ** 2))
        print(f"{video.name}  {len(turns)} разворотов  T={fit[0]:.7f} с  "
              f"RMS времён={rms * 1000:.2f} мс")
