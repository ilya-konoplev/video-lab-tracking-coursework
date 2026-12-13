"""Сбор 4 углов листа А4 для калибровки a4_sheet (схема «клик-зум-клик»).

Запуск:
  uv run python -m src.pick_corners data/videos/<видео>

Порядок: TL (лев-верх) -> TR (прав-верх) -> BR (прав-низ) -> BL (лев-низ).
Управление: клик грубо -> приближает -> клик точно; +/- размер зоны,
u отменить, r сброс, s готово (сохранит configs/a4_<имя>.json), q выход.
"""
from __future__ import annotations

import os
import sys

from src.calibration import save_corners
from src.picker import pick_points

LABELS = ["TL (лев-верх)", "TR (прав-верх)", "BR (прав-низ)", "BL (лев-низ)"]


def main():
    if len(sys.argv) < 2:
        print("использование: uv run python -m src.pick_corners <видео>")
        return
    video = sys.argv[1]
    pts = pick_points(video, 4, LABELS)
    if len(pts) != 4:
        print("отменено — файл не сохранён")
        return
    os.makedirs("configs", exist_ok=True)
    name = os.path.splitext(os.path.basename(video))[0]
    path = f"configs/a4_{name}.json"
    save_corners(path, video, pts)
    print("сохранено:", path)


if __name__ == "__main__":
    main()
