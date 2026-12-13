"""Анализ колебаний математического и пружинного маятников по видео."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from math import isfinite, pi
from pathlib import Path

import numpy as np
import pandas as pd

from src.motion import color, read_tracks
from src.physics import fit_period


def measure_period(track: pd.DataFrame, coordinate: str) -> dict:
    valid = track.dropna(subset=[coordinate])
    if len(valid) < 8 or len(valid) <= len(track) / 2:
        raise ValueError("В большинстве кадров должна определяться координата груза. "
                         "Проверьте цветовые метки или выберите участок без перекрытий.")
    fit = fit_period(valid.t.to_numpy(), valid[coordinate].to_numpy())
    if np.diff(valid.t).max() >= fit.period_s:
        raise ValueError("В треке потеряно не менее одного периода подряд. "
                         "Выберите непрерывный участок с несколькими колебаниями.")
    if fit.amplitude < 2 or fit.rms > 0.5 * fit.amplitude:
        raise ValueError("В треке слабо выражено колебание вдоль измеряемой оси. "
                         "Проверьте метки, ракурс и границы участка.")
    return {
        "fit": asdict(fit),
        "cycles_observed": float((valid.t.iloc[-1] - valid.t.iloc[0]) / fit.period_s),
    }


def analyze_video(video: Path, *, model="pendulum", length_m=None, length_unc_m=None,
                  mass_kg=None, spring_mass_kg=None, fps=None, start_s=0, end_s=None,
                  bob_config=None, pivot_config=None) -> tuple[pd.DataFrame, dict]:
    """Оценить период и доступные физические величины. Замеры нужны для g или k."""
    if model not in ("pendulum", "spring"):
        raise ValueError(f"Неизвестная модель колебаний {model!r}")

    numeric = {"length_m": length_m, "length_unc_m": length_unc_m, "mass_kg": mass_kg,
               "spring_mass_kg": spring_mass_kg, "fps": fps, "start_s": start_s, "end_s": end_s}
    for name, value in numeric.items():
        if value is None and name != "start_s":
            continue
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError(f"{name} должно быть конечным неотрицательным числом")
    if length_m == 0 or mass_kg == 0 or fps == 0:
        raise ValueError("Длина, масса груза и частота съёмки должны быть больше нуля")
    if end_s is not None and end_s <= start_s:
        raise ValueError("Конец участка должен следовать за началом")

    detectors = {"bob": color(bob_config or None)}
    if model == "pendulum":
        detectors["pivot"] = color(pivot_config or None, blue=True)
    tracks, time_info = read_tracks(video, detectors, fps=fps, start_s=start_s, end_s=end_s)

    track = tracks["bob"].rename(columns={"x_px": "x_bob_px", "y_px": "y_bob_px"})
    track = track.drop(columns=["radius_px", "confidence"])
    summary = {
        "video": str(video), "model": model, "fps": time_info["fps"], "container_fps": time_info["container_fps"],
        "start_s": start_s, "end_s": end_s, "frames": len(track),
        "bob_frames": int(track.x_bob_px.count()), "status": time_info["status"],
        "start_frame": time_info["start_frame"],
        "end_frame_exclusive": time_info["end_frame_exclusive"],
    }
    coordinate = "y_bob_px"
    if model == "pendulum":
        # Обе таблицы построены вместе: строки относятся к одним и тем же кадрам.
        track[["x_pivot_px", "y_pivot_px"]] = tracks["pivot"][["x_px", "y_px"]]
        track["x_rel_px"] = track.x_bob_px - track.x_pivot_px
        track["y_rel_px"] = track.y_pivot_px - track.y_bob_px  # Y вверх
        coordinate = "x_rel_px"
        summary.update(length_m=length_m, length_unc_m=length_unc_m,
                       pivot_frames=int(track.x_pivot_px.count()), paired_frames=int(track.x_rel_px.count()))
    else:
        summary.update(mass_kg=mass_kg, spring_mass_kg=spring_mass_kg)

    if time_info["status"] != "ok":
        summary["reason"] = time_info["reason"]
        return track, summary
    try:
        summary.update(measure_period(track, coordinate))
    except ValueError as exc:
        summary.update(status="unusable", reason=str(exc))
        return track, summary

    omega_squared = (2 * pi / summary["fit"]["period_s"])**2
    if model == "pendulum":
        if length_m is None:
            summary.update(status="needs_measurement", reason="Для g нужна длина от подвеса до центра груза.")
        else:
            summary.update(g_m_s2=omega_squared * length_m,
                           g_unc_from_length_m_s2=None if length_unc_m is None else omega_squared * length_unc_m)
    elif mass_kg is None:
        summary.update(status="needs_measurement", reason="Для жёсткости нужна полная подвешенная масса.")
    else:
        effective_mass = mass_kg + (spring_mass_kg or 0) / 3
        summary.update(k_n_m=omega_squared * effective_mass)
    return track, summary


def save_result(outdir: Path, track: pd.DataFrame, summary: dict) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    model = summary["model"]
    track.to_csv(outdir / f"{model}_track.csv", index=False)
    report_path = outdir / f"{model}.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Математический маятник: видео → T и g")
    parser.add_argument("video", type=Path)
    parser.add_argument("--length-m", type=float, required=True, help="от подвеса до центра груза")
    parser.add_argument("--length-unc-m", type=float, help="абсолютная неопределённость замера длины, м")
    parser.add_argument("--fps", type=float, help="частота съёмки, если отличается от частоты файла")
    parser.add_argument("--start-s", type=float, default=0, help="начало участка по времени съёмки")
    parser.add_argument("--end-s", type=float, help="конец участка по времени съёмки, не включая границу")
    parser.add_argument("--bob-config", help="JSON HSV для груза, по умолчанию жёлтый или жёлто-зелёный")
    parser.add_argument("--pivot-config", help="JSON HSV для метки подвеса, по умолчанию синяя")
    parser.add_argument("--outdir", type=Path)
    args = parser.parse_args()
    try:
        track, summary = analyze_video(args.video, length_m=args.length_m, length_unc_m=args.length_unc_m,
                                       fps=args.fps, start_s=args.start_s, end_s=args.end_s,
                                       bob_config=args.bob_config, pivot_config=args.pivot_config)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    outdir = args.outdir or Path("data/results") / args.video.stem
    save_result(outdir, track, summary)
    if summary["status"] == "unusable":
        parser.exit(1, f"{summary['reason']} Трек и диагностика сохранены в {outdir}\n")
    print(f"T = {summary['fit']['period_s']:.5f} с, g = {summary['g_m_s2']:.3f} м/с². "
          f"Парных детекций {summary['paired_frames']}/{len(track)}. Результаты в {outdir}")


if __name__ == "__main__":
    main()
