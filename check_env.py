#!/usr/bin/env python3
"""
check_env.py — проверка окружения (Этап 1).

Что делает:
  1. Печатает версии Python и ключевых библиотек.
  2. Прогоняет headless-проверки OpenCV (создание кадра, перевод в HSV, маска) —
     без окна, поэтому работает даже там, где нет экрана.
  3. Если передан путь к видео и файл существует — открывает его, читает первый
     кадр, печатает fps / разрешение / число кадров. Иначе генерирует
     синтетический кадр (реальных видео пока нет — они появятся на Этапе 2).
  4. Показывает кадр в окне OpenCV и проверяет обработку кликов мыши: клик рисует
     кружок и печатает координаты. Это ровно тот механизм, что понадобится для
     калибровки по углам листа А4 (Этап 4). Пропускается флагом --headless.

Использование:
  uv run python check_env.py                 # синтетический кадр + окно
  uv run python check_env.py path/to.mp4     # первый кадр видео + окно
  uv run python check_env.py --headless      # без окна (только проверки/версии)
"""

from __future__ import annotations

import argparse
import os
import platform
import sys


def print_versions():
    """Импортировать библиотеки и напечатать их версии. Возвращает (cv2, np)."""
    import cv2
    import matplotlib
    import numpy as np
    import pandas as pd
    import scipy

    print("=== Версии ===")
    print(f"Python      : {platform.python_version()}  ({sys.executable})")
    print(f"OpenCV      : {cv2.__version__}")
    print(f"NumPy       : {np.__version__}")
    print(f"SciPy       : {scipy.__version__}")
    print(f"Matplotlib  : {matplotlib.__version__}")
    print(f"Pandas      : {pd.__version__}")
    return cv2, np


def make_synthetic_frame(cv2, np, w: int = 1280, h: int = 720):
    """Кадр-заглушка: тёмный фон + оранжевый «мяч» + подпись."""
    frame = np.full((h, w, 3), 40, dtype=np.uint8)          # тёмно-серый фон
    cv2.circle(frame, (w // 2, h // 2), 40, (0, 165, 255), -1)  # «мяч» (BGR оранжевый)
    cv2.putText(frame, "SYNTHETIC TEST FRAME (video appears in stage 2)",
                (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return frame


def load_first_frame(cv2, video_path: str):
    """Открыть видео и вернуть его первый кадр, либо None при ошибке."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[!] Не удалось открыть видео: {video_path}")
        return None
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print(f"[!] Видео открылось, но первый кадр не читается: {video_path}")
        return None
    print("=== Видео ===")
    print(f"Файл        : {video_path}")
    print(f"Разрешение  : {w}x{h}")
    print(f"FPS         : {fps:.3f}")
    print(f"Кадров      : {n}")
    return frame


def hsv_selftest(cv2, np, frame) -> None:
    """Headless-проверка: перевод в HSV и построение маски не падают."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (10, 100, 100), (25, 255, 255))  # оранжевый диапазон
    print("=== Self-test OpenCV (headless) ===")
    print(f"HSV-кадр    : {hsv.shape}, ненулевых пикселей маски: {int(np.count_nonzero(mask))}")


def show_window(cv2, frame) -> None:
    """Окно + проверка кликов мыши: клик рисует кружок и печатает координаты."""
    win = "check_env — кликай по кадру (проверка мыши), ESC/q — выход"
    clicks: list[tuple[int, int]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))
            cv2.circle(frame, (x, y), 6, (0, 0, 255), -1)
            print(f"клик #{len(clicks)}: x={x}, y={y}")

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    print("=== Окно ===")
    print("Кликай по картинке — проверяем, что OpenCV ловит мышь. ESC или q — закрыть.")
    while True:
        cv2.imshow(win, frame)
        key = cv2.waitKey(20) & 0xFF
        if key in (27, ord("q")):
            break
        # окно закрыли крестиком
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()
    print(f"Всего кликов: {len(clicks)}")


def check_ml_stack() -> None:
    """Версии ML-стека (torch/ultralytics/trackpy) и доступность Apple MPS.

    MPS — это GPU процессоров Apple M-серии; на нём считает YOLO в фазе D.
    Если MPS недоступен, нейросеть просто работает на CPU (device='cpu').
    """
    print("=== ML-стек (фазы D-E) ===")
    try:
        import torch

        print(f"PyTorch     : {torch.__version__}")
        avail = torch.backends.mps.is_available()
        built = torch.backends.mps.is_built()
        print(f"MPS         : available={avail}, built={built}")
        if avail:
            try:
                x = torch.ones(3, device="mps") * 2  # быстрый расчёт на GPU
                _ = float(x.sum())
                print("MPS-тест    : вычисление на GPU прошло → device='mps' готов для YOLO")
            except Exception as exc:  # noqa: BLE001
                print(f"MPS-тест    : ОШИБКА вычисления на mps: {exc}")
        else:
            print("MPS         : недоступен → YOLO будет считать на CPU (device='cpu')")
    except Exception as exc:  # noqa: BLE001
        print(f"PyTorch/MPS : не проверено ({exc})")

    for name in ("ultralytics", "trackpy"):
        try:
            mod = __import__(name)
            print(f"{name:12}: {getattr(mod, '__version__', '?')}")
        except Exception as exc:  # noqa: BLE001
            print(f"{name:12}: не импортируется ({exc})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Проверка окружения (Этап 1)")
    parser.add_argument("video", nargs="?", default=None,
                        help="путь к видео (необязательно; без него — синтетический кадр)")
    parser.add_argument("--headless", action="store_true",
                        help="не открывать окно (только версии и self-test)")
    args = parser.parse_args()

    try:
        cv2, np = print_versions()
    except Exception as exc:  # noqa: BLE001 — хотим понятное сообщение, а не трейс
        print(f"[FAIL] Не удалось импортировать библиотеки: {exc}")
        return 1

    check_ml_stack()

    frame = None
    if args.video and os.path.exists(args.video):
        frame = load_first_frame(cv2, args.video)
    elif args.video:
        print(f"[!] Файл не найден: {args.video} — используем синтетический кадр.")

    if frame is None:
        frame = make_synthetic_frame(cv2, np)
        print("=== Кадр ===")
        print("Реального видео нет — синтетический кадр (видео добавим на Этапе 2).")

    hsv_selftest(cv2, np, frame)

    if args.headless:
        print("\n[OK] Headless-проверки пройдены. Окно пропущено (--headless).")
        return 0

    show_window(cv2, frame)
    print("\n[OK] Окружение работает: библиотеки на месте, окно и клики мыши проверены.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
