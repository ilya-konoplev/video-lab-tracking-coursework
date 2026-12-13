"""Воспроизвести предварительный анализ восьми просмотренных сбросов Pixel 7."""
from __future__ import annotations

import json
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from src.calibration import calibrate_ruler
from src.physics import analyze, fit_constant_acceleration, report


def playback_times(source: Path) -> np.ndarray:
    """Один пакет на кадр для исходников Pixel 7 без B-кадров."""
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "packet=pts:stream=time_base,has_b_frames,nb_frames",
        "-of", "json", str(source),
    ], text=True))
    stream, = probe["streams"]
    ticks = np.array([int(packet["pts"]) for packet in probe["packets"]])
    if stream["has_b_frames"] or len(ticks) != int(stream["nb_frames"]) or np.any(np.diff(ticks) <= 0):
        raise ValueError(f"нельзя сопоставить пакеты и кадры по порядку: {source.name}")
    return ticks * float(Fraction(stream["time_base"]))


def compare_timing(track_m: pd.DataFrame, pts_window: np.ndarray, frame_count: int,
                   fps: int, scale_unc: float) -> dict:
    """Сравнить равномерное время с PTS, сохраняя метаданные частоты съёмки."""
    if len(pts_window) != frame_count:
        raise ValueError(f"число PTS ({len(pts_window)}) отличается от числа кадров ({frame_count})")
    pts = pts_window - pts_window[0]
    # Слоу-мо Pixel замедлено относительно воспроизведения с номиналом 30 кадр/с.
    slow_factor = fps / 30 if fps in (120, 240) else 1
    pts /= slow_factor
    mean_step = pts[-1] / (frame_count - 1)
    frames = track_m.frame.to_numpy(int)
    timed_track = track_m.assign(t=pts[frames])
    timed_fit = analyze(timed_track, scale_rel_unc=scale_unc)
    fall = next((flight for flight in timed_fit.flights if flight.kind == "падение"), None)
    return {
        "pts_effective_fps": 1 / mean_step,
        "pts_max_step_deviation_ms": 1000 * np.max(np.abs(np.diff(pts) - mean_step)),
        "g_pts": timed_fit.g.g if timed_fit.g else None,
        "g_fall_pts": fall.g if fall else None,
        "e_height_pts": timed_fit.bounces.e_height,
        "e_time_pts": timed_fit.bounces.e_time,
    }


def compare_manual_centers(track_m: pd.DataFrame, labels: pd.DataFrame, scale: float) -> dict:
    """Сравнить ручной отсчёт и детектор на одинаковых кадрах после пальца."""
    checked = labels.merge(track_m[["frame", "t", "y_px"]], on="frame", validate="one_to_one")
    if len(checked) != len(labels) or checked.y_px.isna().any():
        raise ValueError("не найдены автоматические координаты для ручных отсчётов")
    unobstructed = checked.loc[checked.note != "палец"]
    lo, hi = unobstructed.frame.min(), unobstructed.frame.max()
    flight = track_m.loc[track_m.frame.between(lo, hi)].dropna(subset=["y_m"])

    t = unobstructed.t.to_numpy()
    tau = t - t.mean()
    model = np.column_stack((tau ** 2, tau, np.ones(len(t))))
    # Ускорение линейно по координатам. Сдвигаем каждый ручной отсчёт
    # внутри его условного допуска, чтобы получить максимальный сдвиг g.
    weights = 2 * scale * np.linalg.pinv(model)[0]
    difference = checked.y_px - checked.manual_y_px
    return {
        "labeled_frames": len(checked),
        "rms_difference_px": np.sqrt(np.mean(difference ** 2)),
        "max_abs_difference_px": np.max(abs(difference)),
        "first_frame_without_finger": lo,
        "last_labeled_frame": hi,
        "g_sparse_detector": weights @ unobstructed.y_px,
        "g_sparse_manual": weights @ unobstructed.manual_y_px,
        "g_manual_reading_sensitivity": abs(weights) @ unobstructed.reading_margin_px,
        "g_detector_without_finger": -fit_constant_acceleration(flight.t, flight.y_m).acceleration_m_s2,
        "g_detector_trim_2_end_frames": -fit_constant_acceleration(
            flight.t.iloc[:-2], flight.y_m.iloc[:-2]
        ).acceleration_m_s2,
    }


def main() -> None:
    results_dir = Path("data/results")
    out = results_dir / "physics-board-2026-11-26"
    measurements = pd.read_csv(Path(__file__).with_name("calibration_recheck_2026_11_26.csv"))
    hand_labels = pd.read_csv(Path(__file__).with_name("physics_hand_labels_2026_11_26.csv"))
    sources = Path("data/videos/26,11,26")
    intervals = pd.read_csv(sources / "intervals.csv").set_index("id")
    # Перед отпусканием оставляем небольшой участок удержания мяча.
    start_frames = {"30-06": 40, "120-06": 166}
    summary = []
    manual_checks = []
    for fps, drops in ((30, ("30-01", "30-06")), (60, ("60-01", "60-09")),
                       (120, ("120-04", "120-06")), (240, ("240-01", "240-05"))):
        samples = measurements.loc[measurements.fps == fps].dropna(subset=["ruler_mm_px"])
        median_scale = samples.ruler_mm_px.median()
        # Берём пару черт одного кадра, чей масштаб ближе всего к медиане.
        ruler = samples.loc[(samples.ruler_mm_px - median_scale).abs().idxmin()]
        pts = playback_times(sources / intervals.at[drops[0], "исходник"])
        for drop in drops:
            track = pd.read_csv(results_dir / "detector-review" / drop / "track.csv")
            start = start_frames.get(drop, 0)
            selected = track.loc[track.frame >= start]
            # В таблице обследования для одной полосы даны только вертикальные
            # координаты черт. Допуски длины и точек — типовые calibrate_ruler.
            calibration = calibrate_ruler(selected, (0, ruler.top_y), (0, ruler.bottom_y), 0.5)
            fit = analyze(calibration.df, scale_rel_unc=calibration.rel_uncertainty)
            fit.notes.insert(0, "Предварительно: время сенсора и систематики масштаба не измерены")
            lo = intervals.at[drop, "начало_воспроизведения_с"]
            hi = intervals.at[drop, "конец_воспроизведения_с"]
            timing = compare_timing(calibration.df, pts[(lo <= pts) & (pts < hi)], len(track),
                                    fps, calibration.rel_uncertainty)
            labels = hand_labels[hand_labels.id == drop]
            if not labels.empty:
                manual_checks.append({"id": drop, **compare_manual_centers(
                    calibration.df, labels, calibration.scale_m_per_px,
                )})
            folder = out / drop
            folder.mkdir(parents=True, exist_ok=True)
            calibration.df.to_csv(folder / "track_m.csv", index=False)
            (folder / "calib.json").write_text(json.dumps({
                "mode": calibration.mode,
                "scale_m_per_px": calibration.scale_m_per_px,
                "rel_uncertainty": calibration.rel_uncertainty,
                "notes": [*calibration.notes, fit.notes[0]],
                "ruler_playback_s": ruler.playback_s,
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            (folder / "physics.json").write_text(
                json.dumps(asdict(fit), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            (folder / "report.txt").write_text(report(fit) + "\n", encoding="utf-8")
            falling = next((flight for flight in fit.flights if flight.kind == "падение"), None)
            summary.append({
                "id": drop, "fps": fps, "start_frame": start,
                "frames_detected": int(track.y_px.notna().sum()), "frames_total": len(track),
                "ruler_playback_s": ruler.playback_s, "scale_mm_px": 1000 * calibration.scale_m_per_px,
                "g_fall": falling.g if falling else None, "g_fall_stat": falling.g_err if falling else None,
                "g": fit.g.g if fit.g else None,
                "g_stat": fit.g.stat if fit.g else None,
                "g_scale": fit.g.scale if fit.g else None,
                "g_partial_unc": fit.g.total if fit.g else None,
                "heights_cm": ";".join(f"{h * 100:.1f}" for h in fit.bounces.heights_m),
                "h0_present": falling is not None and bool(fit.bounces.heights_m),
                "e_height": fit.bounces.e_height, "e_time": fit.bounces.e_time,
                **timing,
                # Модель камеры-обскуры: центр мяча на 1 см ближе доски при D = 2 м.
                "g_if_1cm_closer": fit.g.g * (1 - 0.01 / 2.0) if fit.g else None,
            })
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(manual_checks).to_csv(out / "manual_center_comparison.csv", index=False)
    print(out / "summary.csv")


if __name__ == "__main__":
    main()
