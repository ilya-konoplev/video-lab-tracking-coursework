"""CLI: применить калибровку к треку -> трек в метрах (track_m.csv).

Примеры:
  # по измеренному диаметру мяча (быстро, без кликов):
  uv run python -m src.calibrate data/results/1080-240fps/track.csv \
      --mode ball_custom --diameter 65.7

  # по листу А4 (сначала собрать углы: python -m src.pick_corners <видео>):
  uv run python -m src.calibrate data/results/4k1-60fps/track.csv \
      --mode a4_sheet --corners configs/a4_4k1.json

Пишет track_m.csv рядом с входным треком и печатает масштаб + погрешность.
Флаг --g-preview даёт ЧЕРНОВОЙ g по параболе (настоящая физика с Δg — этап 5).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from src.calibration import (calibrate_a4, calibrate_aruco, calibrate_ball,
                             calibrate_ruler, load_corners, load_ruler)


def _g_preview(df: pd.DataFrame) -> tuple[float, int]:
    """Черновой g: самый длинный участок падения (y_m убывает, т.к. Y вверх)."""
    d = df.dropna(subset=["y_m"]).reset_index(drop=True)
    best, run, prev = [], [], None
    for _, r in d.iterrows():
        if prev is None or r.y_m < prev + 3e-3:      # падает (вниз = y_m убывает)
            run.append((r.t, r.y_m))
        else:
            if len(run) > len(best):
                best = run
            run = [(r.t, r.y_m)]
        prev = r.y_m
    if len(run) > len(best):
        best = run
    t = np.array([p[0] for p in best])
    y = np.array([p[1] for p in best])
    c2, _, _ = np.polyfit(t, y, 2)
    return -2 * c2, len(best)      # y = ... + c2 t^2, ускорение вниз -> g = -2 c2


def main():
    ap = argparse.ArgumentParser(description="Калибровка трека px -> метры")
    ap.add_argument("track_csv")
    ap.add_argument("--mode", choices=["ball_custom", "a4_sheet", "ruler_2point",
                                       "aruco"], required=True)
    ap.add_argument("--ruler", help="JSON с эталонным отрезком (ruler_2point)")
    ap.add_argument("--video", help="видео для поиска маркера (aruco)")
    ap.add_argument("--marker-side", type=float,
                    help="ИЗМЕРЕННАЯ сторона напечатанного маркера, мм (aruco)")
    ap.add_argument("--diameter", type=float, help="диаметр мяча, мм (ball_custom)")
    ap.add_argument("--diameter-unc", type=float, default=1.0,
                    help="погрешность диаметра, мм (по умолчанию 1.0)")
    ap.add_argument("--corners", help="JSON с углами А4 (a4_sheet)")
    ap.add_argument("--gap", type=float, default=0.0,
                    help="на сколько метров объект БЛИЖЕ стены с листом (a4_sheet)")
    ap.add_argument("--camera-dist", type=float, default=None,
                    help="расстояние камера-стена, м (нужно вместе с --gap)")
    ap.add_argument("--g-preview", action="store_true",
                    help="черновой g по параболе (настоящий g — этап 5)")
    args = ap.parse_args()

    df = pd.read_csv(args.track_csv)

    if args.mode == "ball_custom":
        if args.diameter is None:
            ap.error("для ball_custom нужен --diameter (мм)")
        res = calibrate_ball(df, args.diameter, args.diameter_unc)
    elif args.mode == "aruco":
        if not args.video or not args.marker_side:
            ap.error("для aruco нужны --video <видео> и --marker-side <мм>")
        import cv2
        cap = cv2.VideoCapture(args.video)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            ap.error(f"не удалось прочитать кадр из {args.video}")
        res = calibrate_aruco(df, frame, args.marker_side / 1000.0)
    elif args.mode == "ruler_2point":
        if not args.ruler:
            ap.error("для ruler_2point нужен --ruler <json> "
                     "(собрать: python -m src.pick_ruler <видео> --length 0.5)")
        p1, p2, length_m, unc = load_ruler(args.ruler)
        res = calibrate_ruler(df, p1, p2, length_m, unc)
    else:
        if not args.corners:
            ap.error("для a4_sheet нужен --corners <json>")
        res = calibrate_a4(df, load_corners(args.corners),
                           gap_m=args.gap, camera_dist_m=args.camera_dist)

    out_path = os.path.join(os.path.dirname(args.track_csv), "track_m.csv")
    res.df.to_csv(out_path, index=False)
    # Параметры калибровки рядом с треком — их читает физика (src.physics)
    # для бюджета погрешностей Δg.
    calib_path = os.path.join(os.path.dirname(args.track_csv), "calib.json")
    with open(calib_path, "w") as fh:
        json.dump({"mode": res.mode, "rel_uncertainty": res.rel_uncertainty,
                   "scale_m_per_px": res.scale_m_per_px, "notes": res.notes},
                  fh, ensure_ascii=False, indent=2)

    print(res.summary())
    for n in res.notes:
        print("  [!]", n)
    print(f"  сохранено: {out_path}")
    if args.g_preview:
        g, nfall = _g_preview(res.df)
        print(f"  [предпросмотр] g = {g:.2f} м/с² по {nfall} кадрам падения "
              f"(±{res.rel_uncertainty*100:.1f}% от масштаба; настоящий Δg — этап 5)")


if __name__ == "__main__":
    main()
