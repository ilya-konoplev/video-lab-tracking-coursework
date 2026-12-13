"""Проверка пайплайна на синтетике (проверяемый результат Этапа 3).

Генерируем падение с ТОЧНО известными g, траекторией и центром, прогоняем
детектор+трекинг и проверяем:
  1. детектор нашёл мяч во всех кадрах (0% пропусков);
  2. центр совпал с истиной субпиксельно (< 0.5 px);
  3. восстановленное по параболе g совпало с зашитым (< 1%).

Пункт 3 подтверждает, что связка «детектор -> физика» верна В ОТРЫВЕ от масштаба
реального видео: масштаб здесь известен точно.

Запуск как скрипт:  uv run python -m tests.test_pipeline
Или через pytest:   uv run pytest tests/
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd

from src.detector_color import ColorDetector
from src.synth import generate_fall
from src.tracking import track
from src.video_io import VideoReader


def _run(tmp):
    prefix = os.path.join(tmp, "fall")
    mp4, csv, js = prefix + ".mp4", prefix + ".truth.csv", prefix + ".truth.json"
    truth = generate_fall(mp4, csv, js, g=9.81, fps=240.0,
                          scale_px_per_m=1600.0)
    with VideoReader(mp4, fps_override=truth["fps"]) as r:
        df = track(r, ColorDetector())
    gt = pd.read_csv(csv)
    return truth, df, gt


def test_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        truth, df, gt = _run(tmp)

        # 1. без пропусков
        found = int(df.x_px.notna().sum())
        assert found == len(df), f"есть пропуски: {found}/{len(df)}"

        # 2. центр совпал субпиксельно
        err_x = np.abs(df.x_px.values - gt.x_true_px.values)
        err_y = np.abs(df.y_px.values - gt.y_true_px.values)
        assert err_x.max() < 0.5, f"ошибка X {err_x.max():.3f} px"
        assert err_y.max() < 0.5, f"ошибка Y {err_y.max():.3f} px"

        # 3. восстановленное g (масштаб известен точно)
        scale = truth["scale_px_per_m"]
        y_m = df.y_px.values / scale
        t = df.t.values
        c2, c1, c0 = np.polyfit(t, y_m, 2)
        g_rec = 2 * c2
        assert abs(g_rec - truth["g"]) / truth["g"] < 0.01, \
            f"g восстановлено {g_rec:.3f}, зашито {truth['g']}"
        return err_x.max(), err_y.max(), g_rec


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        truth, df, gt = _run(tmp)
        found = int(df.x_px.notna().sum())
        err_x = np.abs(df.x_px.values - gt.x_true_px.values).max()
        err_y = np.abs(df.y_px.values - gt.y_true_px.values).max()
        scale = truth["scale_px_per_m"]
        c2, _, _ = np.polyfit(df.t.values, df.y_px.values / scale, 2)
        g_rec = 2 * c2
        print(f"кадров: {len(df)}, пропусков: {len(df) - found}")
        print(f"макс. ошибка центра: X={err_x:.3f} px, Y={err_y:.3f} px")
        print(f"g: восстановлено {g_rec:.4f}, зашито {truth['g']}  "
              f"(ошибка {100 * abs(g_rec - truth['g']) / truth['g']:.2f}%)")
        print("OK" if err_x < 0.5 and err_y < 0.5 and
              abs(g_rec - truth['g']) / truth['g'] < 0.01 else "FAIL")
