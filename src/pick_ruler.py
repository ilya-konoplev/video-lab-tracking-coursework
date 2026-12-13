"""Сбор 2 точек эталонного отрезка (рулетка/линейка) — калибровка ruler_2point.

Кликаешь два деления с ИЗВЕСТНЫМ расстоянием между ними (например, 0 и 50 см
на рулетке), указываешь это расстояние в метрах — получаешь масштаб.
В отличие от a4_sheet, здесь нет экстраполяции гомографии: масштаб равномерный,
а если рулетка стоит В ПЛОСКОСТИ падения, то нет и параллакса.

Запуск:
  uv run python -m src.pick_ruler data/videos/<видео> --length 0.5

Управление: клик грубо -> приближает -> клик точно; +/- зона, u отменить,
s готово (сохранит configs/ruler_<имя>.json), q выход.
"""
from __future__ import annotations

import argparse
import json
import os

from src.picker import pick_points

LABELS = ["начало отрезка (напр. 0 см)", "конец отрезка (напр. 50 см)"]


def main():
    ap = argparse.ArgumentParser(description="Эталонный отрезок для калибровки")
    ap.add_argument("video")
    ap.add_argument("--length", type=float, required=True,
                    help="истинная длина отрезка между двумя точками, МЕТРЫ")
    ap.add_argument("--unc", type=float, default=0.002,
                    help="погрешность измерения длины, м (по умолчанию 2 мм)")
    args = ap.parse_args()

    pts = pick_points(args.video, 2, LABELS)
    if len(pts) != 2:
        print("отменено — файл не сохранён")
        return
    os.makedirs("configs", exist_ok=True)
    name = os.path.splitext(os.path.basename(args.video))[0]
    path = f"configs/ruler_{name}.json"
    with open(path, "w") as f:
        json.dump({"video": args.video,
                   "points_px": [[float(x), float(y)] for x, y in pts],
                   "length_m": args.length, "length_unc_m": args.unc},
                  f, ensure_ascii=False, indent=2)
    print("сохранено:", path)


if __name__ == "__main__":
    main()
