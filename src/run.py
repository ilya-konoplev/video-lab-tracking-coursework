"""CLI: видео -> трек CSV + отладочный оверлей в data/results/<имя>/.

Примеры:
  uv run python -m src.run data/videos/4k1-60fps.mov
  uv run python -m src.run data/videos/1080-240fps.mov --fps 240
  uv run python -m src.run video.mov --config configs/hsv.json

Для слоу-мо частоту задаём вручную (--fps 240). Если в имени файла есть
«240fps» и --fps не задан, ставим 240 автоматически (с предупреждением).
"""
from __future__ import annotations

import argparse
import os

from src.detector_color import ColorDetector
from src.overlay import render_overlay
from src.tracking import save_csv, track
from src.video_io import VideoReader


def main():
    ap = argparse.ArgumentParser(description="Трекинг мяча на видео")
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=None,
                    help="реальный fps (для слоу-мо 240)")
    ap.add_argument("--config", default=None, help="JSON с HSV-диапазоном")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    name = os.path.splitext(os.path.basename(args.video))[0]
    fps = args.fps
    if fps is None and "240fps" in name:
        fps = 240.0
        print(f"[i] в имени '{name}' есть 240fps -> реальная частота = 240")

    outdir = args.outdir or os.path.join("data", "results", name)
    os.makedirs(outdir, exist_ok=True)

    detector = (ColorDetector.from_config(args.config)
                if args.config else ColorDetector())

    with VideoReader(args.video, fps_override=fps) as r:
        info = r.info
        df = track(r, detector)
    csv_path = os.path.join(outdir, "track.csv")
    save_csv(df, csv_path)

    found = int(df.x_px.notna().sum())
    print(f"{name}: {info.width}x{info.height}, реальные {info.fps:.0f} fps, "
          f"{len(df)} кадров")
    print(f"  мяч найден: {found}/{len(df)} ({100 * found / len(df):.1f}%), "
          f"пропуски {100 * (len(df) - found) / len(df):.1f}%")

    overlay_path = os.path.join(outdir, "overlay.mp4")
    with VideoReader(args.video, fps_override=fps) as r:
        render_overlay(r, df, overlay_path)
    print(f"  сохранено: {csv_path}")
    print(f"            {overlay_path}")


if __name__ == "__main__":
    main()
