"""Листы исходных кадров и расчёт интервалов ручной разметки событий."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pandas as pd

from docs.shooting.cv_study.archive import STUDY, load_shots
from src.run_interval import extract_interval
from src.video_io import VideoReader


@dataclass(frozen=True)
class FrameInterval:
    first: int
    last: int

    def times(self, axis):
        if not 0 <= self.first <= self.last < len(axis):
            raise ValueError(f"Недопустимый диапазон кадров {self.first}–{self.last}")
        return float(axis[self.first]), float(axis[self.last])


def read_interval(row, event):
    lo, hi = row[f"{event}_lo"], row[f"{event}_hi"]
    if pd.isna(lo) and pd.isna(hi):
        return None
    if pd.isna(lo) or pd.isna(hi) or not float(lo).is_integer() or not float(hi).is_integer():
        raise ValueError(f"{row.id}: для {event} укажите два целых номера кадров или оставьте оба пустыми")
    if lo >= hi:
        raise ValueError(f"{row.id}: {event} должен занимать ненулевой интервал кадров")
    return FrameInterval(int(lo), int(hi))


def span(before, after, axis):
    if before is None or after is None:
        return None
    lo1, hi1 = before.times(axis)
    lo2, hi2 = after.times(axis)
    if lo2 <= hi1:
        raise ValueError("Окна последовательных событий должны быть разделены")
    return lo2 - hi1, hi2 - lo1


def summarize(shot, row):
    marks = {name: read_interval(row, name) for name in
             ("release", "transition", "first_turn", "second_turn")}
    nominal = np.arange(len(shot.pts)) / shot.fps
    result = {"id": shot.id, "fps": shot.fps, "split": shot.split}
    for name, mark in marks.items():
        seconds = mark.times(nominal) if mark else None
        result[f"{name}_width_ms"] = 1000 * (seconds[1] - seconds[0]) if seconds else None
    for name, axis in (("uniform", nominal), ("pts", shot.pts)):
        turns = span(marks["first_turn"], marks["second_turn"], axis)
        result[f"between_turns_{name}_min_s"] = turns[0] if turns else None
        result[f"between_turns_{name}_max_s"] = turns[1] if turns else None
    for event, target in (("first_turn", shot.first_contact), ("second_turn", shot.second_contact)):
        mark = marks[event]
        result[f"{event}_contains_previous"] = (
            mark.first <= target <= mark.last if mark is not None and target is not None else None
        )
    return result


def make_sheet(shot, windows, output):
    if any(stop - start > 20 for start, stop in windows):
        raise ValueError("Для одного листа выберите не более 21 кадра вокруг события")
    for start, stop in windows:
        FrameInterval(start, stop).times(shot.pts)
    requested = {index for start, stop in windows for index in range(start, stop + 1)}
    last_requested = max(requested)
    tiles = {}
    with tempfile.TemporaryDirectory(prefix="lab-cv-events-") as directory:
        fragment = Path(directory) / "window.mkv"
        extract_interval(shot.source, shot.start, shot.stop, fragment)
        with VideoReader(str(fragment), shot.fps) as reader:
            for index, _, frame in reader.frames():
                if index in requested:
                    # Шире прежнего ROI, чтобы пограничный контур остался видимым.
                    h, w = frame.shape[:2]
                    sample = frame[int(.34 * h):int(.81 * h), int(.29 * w):int(.60 * w)]
                    height = round(220 * sample.shape[0] / sample.shape[1])
                    tile = cv2.resize(sample, (220, height), interpolation=cv2.INTER_AREA)
                    cv2.putText(tile, f"{shot.id}  f{index}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                                .6, (20, 20, 20), 1, cv2.LINE_AA)
                    tiles[index] = tile
                if index == last_requested:
                    break
    output.mkdir(parents=True, exist_ok=True)
    for start, stop in windows:
        ordered = [tiles[index] for index in range(start, stop + 1)]
        cols = min(7, len(ordered))
        ordered += [np.full_like(ordered[0], 255)] * (-len(ordered) % cols)
        sheet = np.vstack([np.hstack(ordered[i:i + cols]) for i in range(0, len(ordered), cols)])
        cv2.imwrite(str(output / f"{shot.id}_f{start}-{stop}.png"), sheet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marks", type=Path, default=STUDY / "visual_events.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--id", help="интервал архива для формирования листов")
    parser.add_argument("--window", nargs=2, type=int, action="append", metavar=("FIRST", "LAST"))
    args = parser.parse_args()
    shots = {shot.id: shot for shot in load_shots()}
    if args.window:
        if args.id not in shots:
            parser.error("--window требует известный --id")
        make_sheet(shots[args.id], args.window, args.output)
        return
    table = pd.read_csv(args.marks)
    rows = [summarize(shots[row.id], row) for _, row in table.iterrows()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False, float_format="%.8g")


if __name__ == "__main__":
    main()
