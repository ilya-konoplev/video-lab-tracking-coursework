"""Подогнать параболу первого полёта по проверенным границам 36 сбросов."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from docs.shooting.physics_board_2026_11_26 import playback_times
from src.calibration import calibrate_ruler
from src.detector_color import ColorDetector
from src.physics import CONTACT_TRIM_S, MIN_POINTS, analyze, fit_constant_acceleration
from src.run_interval import extract_interval
from src.tracking import track
from src.video_io import VideoReader


def window_fit(track: pd.DataFrame, time_column: str):
    if len(track) < MIN_POINTS:
        return None
    return fit_constant_acceleration(track[time_column], track.y_m)


def rebuild_track(source: Path, start: float, end: float, fps: int,
                  config: Path, track_path: Path) -> None:
    """Пересчитать трек через обычный детектор, без сохранения фрагмента."""
    with TemporaryDirectory(prefix="lab-first-flights-") as temp:
        fragment = Path(temp) / "interval.mkv"
        extract_interval(source, start, end, fragment)
        with VideoReader(fragment, fps_override=fps) as reader:
            samples = track(reader, ColorDetector.from_config(config))
    track_path.parent.mkdir(parents=True, exist_ok=True)
    samples.to_csv(track_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks-dir", type=Path,
                        default=Path("data/results/physics-board-2026-11-26/all-drops"),
                        help="каталог с треками <ID>/track.csv")
    parser.add_argument("--config", type=Path, help="заново получить все треки с этим HSV-конфигом")
    args = parser.parse_args()
    results = args.tracks_dir
    source_dir = Path("data/videos/26,11,26")
    shots = pd.read_csv(source_dir / "intervals.csv").set_index("id")
    report_dir = Path(__file__).parent
    windows = pd.read_csv(report_dir / "physics_flight_windows_2026_11_26.csv").set_index("id")
    if not shots.index.is_unique or not windows.index.is_unique or set(shots.index) != set(windows.index):
        raise ValueError("каждому интервалу должна соответствовать ровно одна строка разметки")
    ruler = pd.read_csv(report_dir / "calibration_recheck_2026_11_26.csv")
    pts_by_source = {name: playback_times(source_dir / name) for name in shots.исходник.unique()}
    summary = []

    for drop, shot in shots.iterrows():
        fps = int(shot["fps_съёмки_тег"])
        start, end = shot["начало_воспроизведения_с"], shot["конец_воспроизведения_с"]
        pts = pts_by_source[shot.исходник]
        pts = pts[(pts >= start) & (pts < end)]
        slow_factor = fps / 30 if fps in (120, 240) else 1
        track_path = results / drop / "track.csv"
        if args.config:
            rebuild_track(source_dir / shot.исходник, start, end, fps, args.config, track_path)
        frames = pd.read_csv(track_path)
        if not np.array_equal(frames.frame, np.arange(len(pts))):
            raise ValueError(f"{drop}: номера кадров не соответствуют окну PTS")
        frames["t_pts"] = (pts - pts[0]) / slow_factor

        samples = ruler.loc[ruler.fps == fps].dropna(subset=["ruler_mm_px"])
        sample = samples.loc[(samples.ruler_mm_px - samples.ruler_mm_px.median()).abs().idxmin()]
        calibrated = calibrate_ruler(frames, (0, sample.top_y), (0, sample.bottom_y), 0.5)
        aruco_vertical = samples[["id0_vertical", "id1_vertical", "id2_vertical"]]
        aruco_scale_mm_px = aruco_vertical.median(axis=1).median()
        row = windows.loc[drop]
        auto = analyze(calibrated.df, scale_rel_unc=calibrated.rel_uncertainty)
        auto_fall = next((flight for flight in auto.flights if flight.kind == "падение"), None)
        statistics = {
            "id": drop, "fps": fps, "height_group": shot["группа_высоты"],
            "total_frames": len(frames), "detected_frames": frames.y_px.notna().sum(),
            "first_clear_frame": row.first_clear_frame, "contact_frame": row.contact_frame,
            "expected_fit_points": 0, "fit_points": 0, "g_nominal": None, "g_pts": None,
            "g_with_aruco_vertical_scale": None,
            "g_automatic": auto_fall.g if auto_fall else None,
            "automatic_fit_points": auto_fall.n if auto_fall else 0,
            "g_stat": None, "g_scale_typical": None, "g_partial_unc": None, "rms_mm": None,
            "g_trim_delta_max": None, "ambiguous_contour_points": None, "g_after_contour_check": None,
            "note": row.note,
        }
        if pd.notna(row.first_clear_frame) and pd.notna(row.contact_frame):
            if not 0 <= row.first_clear_frame < row.contact_frame < len(frames):
                raise ValueError(f"{drop}: ошибочные границы первого полёта")
            # Первое касание оценено по развороту траектории в исходных кадрах.
            before_contact = frames.frame < row.contact_frame - CONTACT_TRIM_S * fps
            flight = calibrated.df.loc[(frames.frame >= row.first_clear_frame) & before_contact]
            clean = flight.dropna(subset=["y_m"])
            statistics["expected_fit_points"], statistics["fit_points"] = len(flight), len(clean)
            nominal = window_fit(clean, "t")
            if nominal and len(clean) >= 0.9 * len(flight):
                timed = window_fit(clean, "t_pts")
                g = -nominal.acceleration_m_s2
                g_scale = abs(g) * calibrated.rel_uncertainty
                # Сдвигаем границы внутрь по отдельности на один кадр или ≈8 мс.
                trim = max(1, round(fps * 0.008))
                alternatives = [window_fit(part, "t") for part in (clean.iloc[trim:], clean.iloc[:-trim])]
                deltas = [abs(g + fit.acceleration_m_s2) for fit in alternatives if fit]
                # Диагностический пересчёт, если выбранный контур содержит
                # менее 80% площади всех допустимых контуров в кадре.
                dominant = clean.loc[clean.confidence >= 0.8]
                ambiguous_count = len(clean) - len(dominant)
                contour_fit = window_fit(dominant, "t") if ambiguous_count else None
                statistics.update({
                    "g_nominal": g, "g_pts": -timed.acceleration_m_s2,
                    "g_with_aruco_vertical_scale": g * aruco_scale_mm_px / (
                        1000 * calibrated.scale_m_per_px
                    ),
                    "g_stat": nominal.acceleration_err_m_s2, "g_scale_typical": g_scale,
                    "g_partial_unc": np.hypot(nominal.acceleration_err_m_s2, g_scale),
                    "rms_mm": nominal.rms_m * 1000,
                    "g_trim_delta_max": max(deltas, default=None),
                    "ambiguous_contour_points": ambiguous_count,
                    "g_after_contour_check": -contour_fit.acceleration_m_s2 if contour_fit else None,
                })
        summary.append(statistics)

    output = results / "first_flights.csv"
    pd.DataFrame(summary).to_csv(output, index=False)
    print(output)


if __name__ == "__main__":
    main()
