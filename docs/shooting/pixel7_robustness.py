"""Аудит 36 сбросов с Pixel 7 из ранее сохранённых треков и исходных PTS."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from docs.shooting.physics_board_2026_11_26 import playback_times
from src.flight_events import measure_events
from src.physics import fit_constant_acceleration

SOURCES = Path("data/videos/26,11,26")
RESULTS = Path("data/results/physics-board-2026-11-26")
CONFIG_TRACKS = ("all-drops", "all-drops-s75")
DOCS = Path(__file__).parent
SCALE_COMPONENTS = {"ruler_length": None, "ruler_clicks": None}


def _max_abs(values):
    return float(np.max(np.abs(values))) if len(values) else None


def _window_diagnostics(table, start, stop):
    """Отсчёты и пропуски на интервале от первой ясной метки до контакта."""
    before = table.loc[table.frame.between(start, stop, inclusive="left")]
    missing = before.loc[before.y_px.isna(), "frame"].tolist()
    valid = before.dropna(subset=["y_px"])
    weak = valid.loc[valid.confidence < .8, "frame"].tolist()
    center_gap = None
    if len(valid) >= 2:
        center_gap = int(np.max(np.diff(valid.frame)) - 1)
    fit = fit_constant_acceleration(valid.t.to_numpy(), valid.y_px.to_numpy()) if len(valid) >= 4 else None
    return {
        "clear_but_missing": " ".join(map(str, missing)),
        "low_confidence": " ".join(map(str, weak)),
        "max_inside_gap_frames": center_gap,
        "clear_visible_frames": len(valid),
        "clear_fit_rms_px": None if fit is None else fit.rms_m,
        "tracking_entire_window_pct": 100 * table.y_px.notna().mean(),
    }


def audit():
    shots = pd.read_csv(SOURCES / "intervals.csv").set_index("id")
    labels = pd.read_csv(DOCS / "physics_flight_windows_2026_11_26.csv").set_index("id")
    rebounds = pd.read_csv(DOCS / "physics_bounce_windows_2026_11_26.csv").set_index("id")
    calibration = pd.read_csv(DOCS / "calibration_recheck_2026_11_26.csv")
    if len(shots) != 36 or not shots.index.is_unique or set(shots.index) != set(labels.index) or set(shots.index) != set(rebounds.index):
        raise ValueError("Ожидались 36 уникальных интервалов с историческими метками событий.")
    pts_by_source = {name: playback_times(SOURCES / name) for name in shots.исходник.unique()}
    rows = []
    for drop_id, shot in shots.iterrows():
        fps = int(shot["fps_съёмки_тег"])
        start, stop = shot["начало_воспроизведения_с"], shot["конец_воспроизведения_с"]
        pts = pts_by_source[shot.исходник]
        pts = pts[(pts >= start) & (pts < stop)]
        slow_factor = fps / 30 if fps in (120, 240) else 1
        capture_from_pts = (pts - pts[0]) / slow_factor
        label = labels.loc[drop_id]
        first_clear, first = int(label.first_clear_frame), int(label.contact_frame)
        second = rebounds.loc[drop_id, "second_contact_frame"]
        second = None if pd.isna(second) else int(second)
        samples = calibration.loc[calibration.fps == fps]
        scale = samples.ruler_mm_px.median() / 1000
        marker_scale = np.median(samples[["id0_vertical", "id1_vertical", "id2_vertical"]].to_numpy())
        for track_set in CONFIG_TRACKS:
            track = pd.read_csv(RESULTS / track_set / drop_id / "track.csv")
            if not np.array_equal(track.frame, np.arange(len(pts))):
                raise ValueError(f"{drop_id}: число или индексы кадров не совпадают с PTS.")
            quality = _window_diagnostics(track, first_clear, first)
            events, quantities = measure_events(track, fps, None, measure_bounce=True,
                                                scale=scale, relative_scale=SCALE_COMPONENTS)
            fall, bounce = events["fall_events"], events["first_bounce"]
            observed = capture_from_pts[first_clear:first + 1]
            point_ids = track.frame.to_numpy(int)
            timed_track = track.assign(t=capture_from_pts[point_ids])
            timed_events, timed_quantities = measure_events(timed_track, fps, None, measure_bounce=True,
                                                            scale=scale, relative_scale=SCALE_COMPONENTS)
            fall_duration = quantities.get("fall_duration_s", {}).get("value")
            timed_duration = timed_quantities.get("fall_duration_s", {}).get("value")
            row = {
                "id": drop_id, "track_set": track_set, "video": shot.исходник,
                "fps_label": fps, "start_playback_s": start, "end_playback_s": stop,
                "frames": len(track), "first_clear_frame": first_clear, "manual_contact_frame": first,
                "manual_second_contact_frame": second,
                "clear_precontact_sample_count": first - first_clear,
                "pts_max_step_deviation_ms_in_window": 1000 * _max_abs(np.diff(capture_from_pts) - 1 / fps),
                "pts_max_step_deviation_ms_clear_fall": 1000 * _max_abs(np.diff(observed) - 1 / fps),
                "pts_vs_uniform_ms_clear_fall": 1000 * (observed[-1] - observed[0] - (first - first_clear) / fps),
                "scale_ruler_mm_px": 1000 * scale, "scale_markers_minus_ruler_pct": 100 * (marker_scale / (1000 * scale) - 1),
                **quality,
                "fall_status": fall["status"], "fall_reason_code": fall.get("reason_code", ""),
                "fall_reason": fall["reason"], "fall_evidence": json.dumps(fall.get("evidence", {}), ensure_ascii=False),
                "duration_s": fall_duration, "estimated_release_frame": fall.get("release_s") * fps if fall_duration is not None else None,
                "estimated_contact_candidate_frame": fall.get("contact_frame", fall.get("evidence", {}).get("contact_candidate_frame")),
                "bounce_status": bounce["status"], "bounce_reason_code": bounce.get("reason_code", ""),
                "estimated_second_contact_frame": bounce.get("second_contact_frame"),
                "bounce_reference": bounce.get("contact_reference"),
                "height_has_full_budget": quantities.get("first_bounce_height_m", {}).get("standard_uncertainty") is not None,
                "pts_fall_status": timed_events["fall_events"]["status"],
                "pts_fall_reason_code": timed_events["fall_events"].get("reason_code", ""),
                "pts_minus_uniform_duration_ms": None if fall_duration is None or timed_duration is None
                else 1000 * (timed_duration - fall_duration),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DOCS / "pixel7_robustness.csv")
    args = parser.parse_args()
    output = audit()
    output.to_csv(args.out, index=False, float_format="%.8g")
    print(output.groupby(["track_set", "fall_status", "bounce_status"]).size().to_string())
    print(args.out)


if __name__ == "__main__":
    main()
