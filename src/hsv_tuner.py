"""Интерактивный подбор HSV-диапазона мяча (ползунки + живая маска).

Запуск (нужно окно, поэтому запускает Илья сам):
  uv run python -m src.hsv_tuner data/videos/4k1-60fps.mov

Крути 6 ползунков (H/S/V min/max) — справа видно бинарную маску в реальном
времени. Клавиши: 'n' — следующий кадр, 's' — сохранить диапазон в configs/hsv.json,
'q'/ESC — выход. Сохранённый конфиг подаётся в трекинг: --config configs/hsv.json
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

from src.detector_color import DEFAULT_HSV_HI, DEFAULT_HSV_LO


def main():
    if len(sys.argv) < 2:
        print("использование: uv run python -m src.hsv_tuner <видео>")
        return
    cap = cv2.VideoCapture(sys.argv[1])
    ok, frame = cap.read()
    if not ok:
        print("не удалось прочитать кадр")
        return
    # уменьшаем для удобного окна
    scale = 640.0 / frame.shape[1]
    frame = cv2.resize(frame, None, fx=scale, fy=scale)

    win = "HSV tuner: n-след.кадр  s-сохранить  q-выход"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    names = ["H min", "S min", "V min", "H max", "S max", "V max"]
    init = list(DEFAULT_HSV_LO) + list(DEFAULT_HSV_HI)
    maxv = [180, 255, 255, 180, 255, 255]
    for n, v, mx in zip(names, init, maxv):
        cv2.createTrackbar(n, win, v, mx, lambda x: None)

    while True:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        vals = [cv2.getTrackbarPos(n, win) for n in names]
        lo = np.array(vals[:3], np.uint8)
        hi = np.array(vals[3:], np.uint8)
        mask = cv2.inRange(hsv, lo, hi)
        mask3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        cv2.imshow(win, np.hstack([frame, mask3]))
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("n"):
            ok, f = cap.read()
            if ok:
                frame = cv2.resize(f, None, fx=scale, fy=scale)
        if key == ord("s"):
            os.makedirs("configs", exist_ok=True)
            cfg = {"hsv_lo": vals[:3], "hsv_hi": vals[3:],
                   "min_area": 30, "max_area": 20000, "morph_ksize": 5}
            with open("configs/hsv.json", "w") as fp:
                json.dump(cfg, fp, ensure_ascii=False, indent=2)
            print("сохранено: configs/hsv.json ->", cfg)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
