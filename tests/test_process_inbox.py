"""Пакетный запуск на синтетических роликах и смешанном входном каталоге."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import cv2
import numpy as np
import pandas as pd

from src.synth import BALL_BGR, BG_BGR
from tests.test_pendulum import make_video

SPRING_K_N_M = 8.0
SPRING_MASS_KG = 0.015


def make_spring_video(path: Path, mass_kg: float) -> float:
    period = 2 * np.pi * np.sqrt((mass_kg + SPRING_MASS_KG / 3) / SPRING_K_N_M)
    fps = 60
    width, height = 320, 320
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise OSError(f"Не удалось записать {path}")
    try:
        for i in range(round((0.6 + 12 * period) * fps)):
            t = max(0, i / fps - 0.6)
            y_px = round(172 + 32 * np.exp(-0.02 * t) * np.cos(2 * np.pi * t / period))
            frame = np.full((height, width, 3), BG_BGR, dtype=np.uint8)
            if not 200 <= i < 215:
                cv2.circle(frame, (160, y_px), 10, BALL_BGR, -1, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
    return period


def run_checks(directory: Path) -> None:
    inbox, outdir = directory / "videos", directory / "results"
    inbox.mkdir(parents=True, exist_ok=True)
    pendulum = "pendulum_L60,3cm_01.mov"
    spring_light, spring_heavy = "spring_m200g_01.mp4", "spring_m350g_01.mp4"
    no_mass, camera_name = "spring_02.mp4", "PXL_0203.MP4"
    damaged, damaged_projectile, unidentified = "pendulum_L60cm_bad.mp4", "projectile_01.mp4", "clip_01.mp4"
    math_period = make_video(inbox / pendulum, 0.603)
    spring_periods = {spring_light: make_spring_video(inbox / spring_light, 0.2),
                      spring_heavy: make_spring_video(inbox / spring_heavy, 0.35)}
    shutil.copyfile(inbox / spring_light, inbox / no_mass)
    shutil.copyfile(inbox / spring_light, inbox / camera_name)
    (inbox / damaged).write_bytes(b"")
    (inbox / damaged_projectile).write_bytes(b"")
    (inbox / unidentified).write_bytes(b"")
    (inbox / "measurements.json").write_text(json.dumps({
        spring_light: {"start_s": 0.6, "spring_mass_kg": SPRING_MASS_KG},
        spring_heavy: {"spring_mass_kg": SPRING_MASS_KG},
        no_mass: {"start_s": 0.6},
        camera_name: {"model": "spring", "mass_kg": 0.2, "start_s": 0.6, "spring_mass_kg": SPRING_MASS_KG},
    }), encoding="utf-8")

    command = [sys.executable, "-m", "src.process_inbox", "--inbox", str(inbox),
               "--outdir", str(outdir), "--source", "synthetic"]
    outcome = subprocess.run(command, capture_output=True, text=True, check=True)
    assert "Видеозаписей: 8" in outcome.stdout
    summary = pd.read_csv(outdir / "summary.csv").set_index("video")
    assert summary.source.eq("synthetic").all()
    assert summary.status.to_dict() == {
        pendulum: "ok", spring_light: "ok", spring_heavy: "ok", no_mass: "needs_measurement",
        damaged: "error", damaged_projectile: "error", unidentified: "needs_model", camera_name: "ok",
    }
    assert abs(summary.at[pendulum, "period_s"] / math_period - 1) < 0.001
    assert abs(summary.at[pendulum, "g_m_s2"] / 9.81 - 1) < 0.002
    for name, reference in spring_periods.items():
        assert abs(summary.at[name, "period_s"] / reference - 1) < 0.005
        assert abs(summary.at[name, "k_n_m"] / SPRING_K_N_M - 1) < 0.01
        assert summary.at[name, "frames"] - summary.at[name, "valid_frames"] == 15
    assert np.isclose(summary.at[no_mass, "period_s"], summary.at[spring_light, "period_s"])
    assert pd.isna(summary.at[no_mass, "k_n_m"])
    assert np.isclose(summary.at[camera_name, "k_n_m"], summary.at[spring_light, "k_n_m"])


class InboxTest(TestCase):
    def test_batch_keeps_available_results(self):
        with TemporaryDirectory() as tmp:
            run_checks(Path(tmp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("data/results/synthetic-inbox"))
    args = parser.parse_args()
    run_checks(args.outdir)
    print(f"Пакетная проверка пройдена. Сводка в {args.outdir / 'results' / 'summary.csv'}")
