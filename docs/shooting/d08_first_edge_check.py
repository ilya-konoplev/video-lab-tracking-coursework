"""Перепроверка D08 по границам груза на кадрах только первой серии."""

from pathlib import Path

import cv2
import numpy as np


INBOX = Path(__file__).resolve().parents[2] / "data/videos/atwood_first_240fps_windows"
FPS_ASSUMED = 240
LEFT, TOP, RIGHT, BOTTOM = 375, 160, 480, 1220
HALF_WIDTH, HALF_HEIGHT = 24, 18
SEARCH_MARGIN = 15
# Имя, границы окна включительно, кадр шаблона, центр шаблона (x, y).
WINDOWS = (
    ("IMG_0528.MOV", 715, 761, 730, 439, 921),
    ("IMG_0529.MOV", 440, 491, 456, 434, 919),
    ("IMG_0530.MOV", 170, 217, 186, 433, 913),
    ("IMG_0531.MOV", 535, 599, 556, 435, 960),
)


def read_edges(video, first, last):
    frames = {}
    capture = cv2.VideoCapture(str(video))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        for frame_number in range(first, last + 1):
            ok, frame = capture.read()
            if not ok:
                raise OSError(f"{video.name}: не удалось прочитать кадр {frame_number}")
            gray = cv2.cvtColor(frame[TOP:BOTTOM, LEFT:RIGHT], cv2.COLOR_BGR2GRAY)
            gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
            gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
            frames[frame_number] = cv2.magnitude(gradient_x, gradient_y)
    finally:
        capture.release()
    return frames


def refine_peak_y(correlation, x, y):
    """Уточняет координату максимума корреляции по трём отсчётам."""
    if 0 < y < correlation.shape[0] - 1:
        before, center, after = correlation[y - 1:y + 2, x]
        curvature = 2 * center - before - after
        if curvature > 0:
            return y + (after - before) / (2 * curvature)
    return float(y)


def check_window(name, first, last, anchor, center_x, center_y):
    edges = read_edges(INBOX / name, first, last)
    x, y = center_x - LEFT, center_y - TOP
    template = edges[anchor][y - HALF_HEIGHT:y + HALF_HEIGHT + 1,
                             x - HALF_WIDTH:x + HALF_WIDTH + 1]
    positions = {anchor: (float(y), 1.0)}
    for sweep in (range(anchor - 1, first - 1, -1), range(anchor + 1, last + 1)):
        previous_y = y
        for frame_number in sweep:
            search_start = int(previous_y) - HALF_HEIGHT - SEARCH_MARGIN
            search_end = int(previous_y) + HALF_HEIGHT + SEARCH_MARGIN + 1
            search = edges[frame_number][search_start:search_end]
            correlation = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            _, similarity, _, (peak_x, peak_y) = cv2.minMaxLoc(correlation)
            previous_y = refine_peak_y(correlation, peak_x, peak_y) + search_start + HALF_HEIGHT
            positions[frame_number] = (previous_y, similarity)
    frame_numbers = np.arange(first, last + 1)
    y, similarity = np.array([positions[index] for index in frame_numbers]).T
    t = (frame_numbers - anchor) / FPS_ASSUMED
    fit = np.polyfit(t, y, 2)
    residual = y - np.polyval(fit, t)
    acceleration = 2 * fit[0]
    rms = np.sqrt(np.mean(residual**2))
    print(f"{name}  a={acceleration:8.2f} пикс/с²  RMS={rms:.3f} пикс  "
          f"min корреляция={min(similarity):.3f}")


if __name__ == "__main__":
    for window in WINDOWS:
        check_window(*window)
