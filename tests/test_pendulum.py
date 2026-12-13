"""Синтетическое испытание CLI. Запуск с --outdir сохраняет входы и результаты."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import cv2
import numpy as np
import pandas as pd

from src.synth import BALL_BGR, BG_BGR

G_REFERENCE = 9.81
FPS = 60
PIVOT_BGR = (230, 35, 10)


def make_video(path: Path, length_m: float, *, shifted=False, stationary=False) -> float:
    period = 2 * np.pi * np.sqrt(length_m / G_REFERENCE)
    width, height = 520, 440
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS / 2 if shifted else FPS, (width, height))
    if not writer.isOpened():
        raise OSError(f"Не удалось записать {path}")
    try:
        for i in range(round(12 * period * FPS)):
            t = i / FPS
            theta = 0 if stationary else 0.10 * np.cos(2 * np.pi * t / period)
            # Весь кадр смещается, в том числе с частотой маятника. В двух
            # коротких интервалах по отдельности закрыты груз и метка.
            dx = 14 * np.sin(2 * np.pi * t / period) + 3 * np.sin(13 * t) if shifted else 0
            dy = 4 * np.cos(23 * t) if shifted else 0
            xp, yp = round(260 + dx), round(44 + dy)
            xb = round(260 + dx + 400 * length_m * np.sin(theta))
            yb = round(44 + dy + 400 * length_m * np.cos(theta))
            frame = np.full((height, width, 3), BG_BGR, dtype=np.uint8)
            if not (shifted and 410 <= i < 430):
                cv2.circle(frame, (xp, yp), 6, PIVOT_BGR, -1, cv2.LINE_AA)
            if not (shifted and 180 <= i < 210):
                cv2.circle(frame, (xb, yb), 10, BALL_BGR, -1, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
    return period


def run_checks(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    cases = [("clean_40", 0.4), ("clean_60", 0.6), ("clean_80", 0.8),
             ("shifted_60", 0.6), ("stationary_60", 0.6)]
    rows = []
    for name, length in cases:
        shifted, stationary = name.startswith("shifted"), name.startswith("stationary")
        video = outdir / f"synthetic_{name}.mp4"
        reference = make_video(video, length, shifted=shifted, stationary=stationary)
        result_dir = outdir / name
        command = [sys.executable, "-m", "src.pendulum", str(video), "--length-m", str(length),
                   "--start-s", "0.25", "--end-s", f"{10 * reference:.9f}", "--outdir", str(result_dir)]
        if shifted:
            command += ["--fps", str(FPS), "--length-unc-m", "0.002"]
        outcome = subprocess.run(command, capture_output=True, text=True)
        assert outcome.returncode == int(stationary), outcome.stderr
        summary = json.loads((result_dir / "pendulum.json").read_text(encoding="utf-8"))
        track = pd.read_csv(result_dir / "pendulum_track.csv")
        assert track.frame.iloc[0] == 15 and (track.t < 10 * reference + 1e-9).all()
        assert len(track) == summary["frames"]
        if stationary:
            assert summary["status"] == "unusable" and "g_m_s2" not in summary
            assert summary["paired_frames"] == summary["frames"]
            rows.append(("synthetic", name, length, "", "", "", "", "", "",
                         summary["paired_frames"], summary["frames"], summary["status"]))
            continue

        expected_lost = 50 if shifted else 0
        assert summary["status"] == "ok"
        assert summary["paired_frames"] == len(track) - expected_lost
        assert int(track.x_rel_px.isna().sum()) == expected_lost
        assert summary["fps"] == FPS and summary["container_fps"] == (FPS / 2 if shifted else FPS)
        g = summary["g_m_s2"]
        period = summary["fit"]["period_s"]
        if shifted:
            assert np.isclose(summary["g_unc_from_length_m_s2"], g * 0.002 / length)
        else:
            assert summary["g_unc_from_length_m_s2"] is None
        assert abs(period / reference - 1) < 0.001, summary
        assert abs(g / G_REFERENCE - 1) < 0.002, summary
        rows.append(("synthetic", name, length, reference, period, period - reference,
                     G_REFERENCE, g, 100 * (g / G_REFERENCE - 1), summary["paired_frames"],
                     summary["frames"], summary["status"]))

    with (outdir / "synthetic_summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("source", "case", "length_m", "period_ref_s", "period_s", "period_error_s",
                         "g_ref_m_s2", "g_m_s2", "g_error_pct", "paired_frames", "frames", "status"))
        writer.writerows(rows)


class PendulumVideoTest(TestCase):
    def test_video_to_physics(self):
        with TemporaryDirectory() as tmp:
            run_checks(Path(tmp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("data/results/synthetic-pendulum"))
    args = parser.parse_args()
    run_checks(args.outdir)
    print(f"Синтетические проверки пройдены: {args.outdir / 'synthetic_summary.csv'}")
