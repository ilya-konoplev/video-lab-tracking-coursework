"""Генератор ArUco-маркеров для печати в ТОЧНОМ физическом размере.

Печатать обязательно в масштабе 100 % («Actual size» / «Масштаб: 100 %»),
БЕЗ «вписать в страницу» — иначе размер поедет. После печати всё равно измерить
сторону штангенциркулем и использовать измеренное значение: принтеры врут.

Примеры:
  # один крупный маркер 180 мм (почти весь А4)
  uv run python -m src.make_aruco --size 180 --ids 0

  # три маркера по 100 мм (id 0,1,2) — расставить вдоль траектории падения
  uv run python -m src.make_aruco --size 100 --ids 0 1 2

Файлы кладутся в configs/print/.
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
from PIL import Image

DPI = 300
MM_PER_INCH = 25.4


def mm2px(mm: float) -> int:
    return int(round(mm * DPI / MM_PER_INCH))


def make_sheet(marker_id: int, size_mm: float, dict_name: str = "DICT_4X4_50"):
    """Лист с одним маркером заданного размера + подпись и поле для замера."""
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    side = mm2px(size_mm)
    img = cv2.aruco.generateImageMarker(d, marker_id, side)

    # белое поле (quiet zone) не меньше одной ячейки маркера с каждой стороны
    quiet = max(mm2px(size_mm / 6.0), mm2px(10))
    W = side + 2 * quiet
    H = side + 2 * quiet + mm2px(18)          # снизу место под подпись
    sheet = np.full((H, W), 255, np.uint8)
    sheet[quiet:quiet + side, quiet:quiet + side] = img

    label = f"{dict_name} id={marker_id}  nominal side {size_mm:.0f} mm"
    cv2.putText(sheet, label, (quiet, H - mm2px(9)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2)
    cv2.putText(sheet, "print at 100% (no scaling), then MEASURE the side",
                (quiet, H - mm2px(2)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    return sheet


def main():
    ap = argparse.ArgumentParser(description="ArUco для печати в точном размере")
    ap.add_argument("--size", type=float, default=130.0,
                    help="сторона маркера, мм (по умолчанию 130 — влезает на А4 "
                         "вместе с белым полем; больше 145 мм на А4 не поместится)")
    ap.add_argument("--ids", type=int, nargs="+", default=[0],
                    help="номера маркеров (по умолчанию 0)")
    ap.add_argument("--dict", default="DICT_4X4_50")
    args = ap.parse_args()

    outdir = os.path.join("configs", "print")
    os.makedirs(outdir, exist_ok=True)
    for i in args.ids:
        sheet = make_sheet(i, args.size, args.dict)
        path = os.path.join(outdir, f"aruco_{args.dict}_id{i}_{args.size:.0f}mm.png")
        # cv2.imwrite НЕ пишет DPI в PNG -> просмотрщики печатают «100%» на глазок
        # (обычно предполагая 72/96 dpi), и физический размер уезжает в разы.
        # Сохраняем через Pillow с явным DPI - тогда «Actual Size»/100% в любом
        # принт-диалоге даёт ровно заданный физический размер.
        Image.fromarray(sheet, mode="L").save(path, dpi=(DPI, DPI))
        print(f"{path}  ({sheet.shape[1]}x{sheet.shape[0]} px @ {DPI} dpi = "
              f"{sheet.shape[1]/DPI*MM_PER_INCH:.0f}x{sheet.shape[0]/DPI*MM_PER_INCH:.0f} мм)")
    print("\nПечать: Scale/Масштаб = 100% (или «Actual Size»), НЕ «Scale to Fit» / "
          "«вписать в страницу». После печати всё равно измерить сторону чёрного "
          "квадрата штангенциркулем и записать — это войдёт в --marker-side.")


if __name__ == "__main__":
    main()
