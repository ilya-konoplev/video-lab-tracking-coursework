"""Извлечение кадров Pixel 7 и подготовка листов для визуальной разметки."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pandas as pd

from docs.shooting.physics_board_2026_11_26 import playback_times
from src.detector_color import ColorDetector
from src.video_io import VideoReader

DOCS = Path(__file__).resolve().parents[1]
ROOT = DOCS.parents[1]
STUDY = Path(__file__).resolve().parent
SOURCES = ROOT / "data/videos/26,11,26"
CONFIG = ROOT / "configs/hsv_pixel7_board.json"

# Один файл на этапе разработки, остальные файлы проверяются целиком.
DEVELOPMENT = "PXL_20261126_174910016.mp4"


@dataclass(frozen=True)
class Shot:
    id: str
    source: Path
    start: float
    stop: float
    fps: int
    width: int
    height: int
    first_clear: int
    first_contact: int
    second_contact: int | None
    scale: float
    pts: np.ndarray

    @property
    def split(self):
        return "development" if self.source.name == DEVELOPMENT else "test"

    @property
    def crop(self):
        x1, y1, x2, y2 = ColorDetector.from_config(str(CONFIG)).roi
        left, top, right, bottom = map(int, (x1 * self.width, y1 * self.height,
                                            x2 * self.width, y2 * self.height))
        # Чётные границы сохраняют фазу цветности и отступ от ROI для морфологии.
        x0, y0 = (left - 8) // 2 * 2, (top - 8) // 2 * 2
        w, h = (right + 9) // 2 * 2 - x0, (bottom + 9) // 2 * 2 - y0
        return x0, y0, w, h

    @property
    def anchor_frame(self):
        return round(.25 * self.fps)


def load_shots() -> list[Shot]:
    table = pd.read_csv(SOURCES / "intervals.csv")
    flight = pd.read_csv(DOCS / "physics_flight_windows_2026_11_26.csv").set_index("id")
    bounce = pd.read_csv(DOCS / "physics_bounce_windows_2026_11_26.csv").set_index("id")
    calibration = pd.read_csv(DOCS / "calibration_recheck_2026_11_26.csv")
    sources = {}
    shots = []
    for drop_id, name, start, stop, fps, *_ in table.itertuples(index=False, name=None):
        source = SOURCES / name
        if source not in sources:
            with VideoReader(str(source)) as reader:
                width, height = reader.info.width, reader.info.height
            sources[source] = width, height, playback_times(source)
        width, height, pts = sources[source]
        window = pts[(pts >= start) & (pts < stop)]
        capture = (window - window[0]) / (fps / 30 if fps in (120, 240) else 1)
        first_clear, first = flight.loc[drop_id, ["first_clear_frame", "contact_frame"]]
        second = bounce.loc[drop_id, "second_contact_frame"]
        scale = calibration.loc[calibration.fps == fps, "ruler_mm_px"].median() / 1000
        shots.append(Shot(drop_id, source, start, stop, fps, width, height,
                          int(first_clear), int(first), None if pd.isna(second) else int(second),
                          scale, capture))
    return shots


def extract(shot: Shot, cache: Path) -> Path:
    """FFV1, границы PTS как в src.run_interval и ROI в исходных пикселях."""
    fragment = cache / f"{shot.id}.mkv"
    if fragment.exists():
        return fragment
    x0, y0, width, height = shot.crop
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=color_range", "-of", "json", str(shot.source)
    ]))
    full_range = probe["streams"][0].get("color_range") == "pc"
    temp = fragment.with_suffix(".tmp.mkv")
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-threads", "2", "-ss", str(shot.start),
        "-i", str(shot.source), "-t", str(shot.stop - shot.start),
        "-map", "0:v:0", "-an", "-map_metadata", "-1", "-filter_threads", "1",
        "-vf", f"crop={width}:{height}:{x0}:{y0}:exact=1",
        "-c:v", "ffv1", "-threads", "2", *(["-color_range", "pc"] if full_range else []),
        "-fps_mode", "passthrough", "-enc_time_base", "filter", str(temp),
    ], check=True)
    with VideoReader(str(temp)) as reader:
        if (reader.width, reader.height) != (width, height):
            raise ValueError(f"{shot.id}: размеры не соответствуют исходнику")
    count = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(temp),
    ], text=True).strip()
    if int(count) != len(shot.pts):
        raise ValueError(f"{shot.id}: {count} кадров вместо {len(shot.pts)}")
    temp.replace(fragment)
    return fragment


def reference_frames(shot):
    """Фиксированный якорь и независимая пара наблюдений для оценки центра."""
    middle = (shot.first_clear + shot.first_contact) // 2
    rebound = (shot.first_contact + shot.second_contact) // 2 if shot.second_contact else None
    return {"anchor": shot.anchor_frame, "fall": middle, "rebound": rebound}


def save_review_tile(shot, fragment, out):
    """Координатная сетка через 20 px в изображении шириной 200 px."""
    frames = {idx: kind for kind, idx in reference_frames(shot).items() if idx is not None}
    tiles = {}
    with VideoReader(str(fragment), shot.fps) as reader:
        for index, _, frame in reader.frames():
            if index not in frames:
                continue
            kind = frames[index]
            # Точка в плитке переводится в исходную по crop и ширине плитки.
            h = round(200 * frame.shape[0] / frame.shape[1])
            tile = cv2.resize(frame, (200, h), interpolation=cv2.INTER_AREA)
            grid = tile.copy()
            for x in range(20, 200, 20):
                cv2.line(grid, (x, 0), (x, h), (245, 245, 245), 1)
            for y in range(20, h, 20):
                cv2.line(grid, (0, y), (200, y), (245, 245, 245), 1)
            cv2.addWeighted(grid, .28, tile, .72, 0, tile)
            for y in range(40, h, 40):
                cv2.putText(tile, str(y), (2, y), cv2.FONT_HERSHEY_SIMPLEX, .38, (20, 20, 20), 1)
            cv2.putText(tile, f"{shot.id} {kind}  f{index}", (3, 15),
                        cv2.FONT_HERSHEY_SIMPLEX, .44, (20, 20, 20), 1, cv2.LINE_AA)
            tiles[kind] = tile
            if len(tiles) == len(frames):
                break
    for kind, tile in tiles.items():
        cv2.imwrite(str(out / f"{shot.id}-{kind}.png"), tile)


def prepare(cache: Path, review: Path | None, shots: list[Shot]):
    cache.mkdir(parents=True, exist_ok=True)
    if review:
        review.mkdir(parents=True, exist_ok=True)

    def prepare_one(shot):
        fragment = extract(shot, cache)
        if review:
            save_review_tile(shot, fragment, review)
        print(f"{shot.id}: {len(shot.pts)}", flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(prepare_one, shots))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    prepare(args.cache, args.review, load_shots())
