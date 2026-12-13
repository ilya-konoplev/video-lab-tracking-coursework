"""Генератор синтетического видео свободного падения — эталон с точной истиной.

Зачем: у реального видео истинный масштаб неизвестен (рулетка врёт ~1.5%,
размер мяча ~15%). Синтетика даёт ТОЧНЫЕ g, траекторию, центр и радиус в каждом
кадре — на ней проверяем детектор (субпиксельная точность центра) и физику
(этап 5 обязан восстановить зашитое g). Это «уровень геометрии» по вердикту
R&D: чистый круг по параболе, БЕЗ шума/смаза/тряски (их добавим позже, когда
появится потребитель — этапы 7/10/12).

Выход:
  <out>.mp4       — видео (тот же путь чтения, что и реальное -> тест video_io)
  <out>.truth.csv — истина: frame, t, x_true_px, y_true_px, r_true_px
  <out>.truth.json— зашитые g, y0, v0, fps, scale_px_per_m, diameter_mm
"""
from __future__ import annotations

import json

import cv2
import numpy as np

# Жёлто-зелёный «теннисный» мяч (BGR), гарантированно попадает в HSV 25..50.
BALL_BGR = (0, 215, 215)
BG_BGR = (40, 40, 40)


def generate_fall(out_mp4: str, out_csv: str, out_json: str, *,
                  g: float = 9.81, y0_m: float = 0.05, v0_m: float = 0.0,
                  fps: float = 240.0, scale_px_per_m: float = 1600.0,
                  diameter_mm: float = 67.0, width: int = 1080,
                  height: int = 1920, x_m: float = 0.30) -> dict:
    """Нарисовать падение мяча по y=y0+v0*t+g*t^2/2 и записать видео + истину.

    Кадры генерируются, пока мяч виден. Возвращает словарь истины.
    """
    r_px = (diameter_mm / 1000.0 / 2.0) * scale_px_per_m
    x_px = x_m * scale_px_per_m
    writer = cv2.VideoWriter(
        out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))

    # субпиксельный центр через параметр shift (координаты в долях 1/2^SHIFT px)
    SHIFT = 4
    f = 1 << SHIFT

    rows = []
    k = 0
    while True:
        t = k / fps
        y_m = y0_m + v0_m * t + 0.5 * g * t * t
        y_px = y_m * scale_px_per_m
        if y_px + r_px > height:           # держим мяч ЦЕЛИКОМ в кадре
            break
        frame = np.full((height, width, 3), BG_BGR, np.uint8)
        cv2.circle(frame, (int(round(x_px * f)), int(round(y_px * f))),
                   int(round(r_px * f)), BALL_BGR, -1,
                   lineType=cv2.LINE_AA, shift=SHIFT)
        writer.write(frame)
        rows.append((k, t, x_px, y_px, r_px))
        k += 1
        if k > 100000:                    # предохранитель
            break
    writer.release()

    with open(out_csv, "w") as f:
        f.write("frame,t,x_true_px,y_true_px,r_true_px\n")
        for k, t, xp, yp, rp in rows:
            f.write(f"{k},{t:.6f},{xp:.4f},{yp:.4f},{rp:.4f}\n")

    truth = {"g": g, "y0_m": y0_m, "v0_m": v0_m, "fps": fps,
             "scale_px_per_m": scale_px_per_m, "diameter_mm": diameter_mm,
             "x_m": x_m, "width": width, "height": height, "n_frames": len(rows)}
    with open(out_json, "w") as f:
        json.dump(truth, f, ensure_ascii=False, indent=2)
    return truth


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Генератор синтетического падения")
    ap.add_argument("out_prefix", help="префикс путей (создаст .mp4/.truth.csv/.truth.json)")
    ap.add_argument("--fps", type=float, default=240.0)
    ap.add_argument("--g", type=float, default=9.81)
    args = ap.parse_args()
    t = generate_fall(f"{args.out_prefix}.mp4", f"{args.out_prefix}.truth.csv",
                      f"{args.out_prefix}.truth.json", g=args.g, fps=args.fps)
    print(f"сгенерировано {t['n_frames']} кадров, g={t['g']}, fps={t['fps']}")
