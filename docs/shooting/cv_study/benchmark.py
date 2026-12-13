"""Сравнить детекторы и неизменённый физический отбор на двух наборах."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from docs.shooting.cv_study.archive import (
    CONFIG, DOCS, STUDY, extract, load_shots, reference_frames,
)
from docs.shooting.cv_study.prototypes import Seed, build_prototypes
from docs.shooting.cv_study.synthetic import SCENARIOS, make_clip
from src.detector_color import ColorDetector
from src.flight_events import measure_events
from src.motion import samples
from src.tracking import track_objects
from src.video_io import VideoReader

SCALE_COMPONENTS = {"ruler_length": None, "ruler_clicks": None}
SYNTHETIC_SPLITS = {
    "development": ((7, 31), (60, 120)),
    "test": ((911, 2039, 3253), (30, 60, 120, 240)),
}


class Timed:
    def __init__(self, detector):
        self.detector = detector
        self.seconds = 0.0

    def detect(self, frame, prev=None):
        start = perf_counter()
        result = self.detector.detect(frame, prev)
        self.seconds += perf_counter() - start
        return result


def detect(frames, color, loose, seed):
    detectors = {"S100": color, "S75": loose, **build_prototypes(color, seed)}
    timed = {name: Timed(detector) for name, detector in detectors.items()}
    tracks = track_objects(frames, timed)
    output = {name: (track, timed[name].seconds) for name, track in tracks.items()}
    if seed is None:
        empty = tracks["S100"].assign(x_px=np.nan, y_px=np.nan, radius_px=np.nan, confidence=0.0)
        output.update(template_seeded=(empty, np.nan), flow_seeded=(empty, np.nan))
    return output


def physical(track, fps, scale):
    track = track.copy()
    try:
        samples(track, ["y_px"])
        window = {"window_ok": True, "window_reason": ""}
    except ValueError as exc:
        window = {"window_ok": False, "window_reason": str(exc)}
    if not track.y_px.notna().any():
        return {**window, "fall_ok": False, "fall_reason": "no_detection",
                "bounce_ok": False, "bounce_reason": "no_detection",
                "fall_with_window_ok": False, "bounce_with_window_ok": False}
    events, quantities = measure_events(track, fps, None, measure_bounce=True,
                                        scale=scale, relative_scale=SCALE_COMPONENTS)
    fall, bounce = events["fall_events"], events["first_bounce"]
    result = {
        **window,
        "fall_ok": fall["status"] == "ok", "fall_reason": fall.get("reason_code", ""),
        "bounce_ok": bounce["status"] == "ok", "bounce_reason": bounce.get("reason_code", ""),
        "fall_with_window_ok": window["window_ok"] and fall["status"] == "ok",
        "bounce_with_window_ok": window["window_ok"] and bounce["status"] == "ok",
        "first_frame": fall.get("contact_frame"), "second_frame": bounce.get("second_contact_frame"),
        "release_s": fall.get("release_s"), "first_s": fall.get("first_contact_s"),
        "second_s": bounce.get("second_contact_s"), "apex_s": bounce.get("apex_s"),
    }
    for name in ("fall_duration_s", "drop_height_m", "first_bounce_height_m"):
        result[name] = quantities.get(name, {}).get("value")
    if result["fall_ok"]:
        values = track.dropna(subset=["y_fall_fit_px"])
        if len(values) >= 3:
            quadratic = np.polyfit(values.t - values.t.mean(), values.y_fall_fit_px, 2)[0]
            result["g_m_s2"] = 2 * quadratic * scale
    return result


def position_metrics(track, centers, radius, visible, absent, distractor, assess):
    predictions = track[["x_px", "y_px"]].to_numpy()
    found = np.isfinite(predictions).all(axis=1)
    eval_visible = visible & assess
    error = np.linalg.norm(predictions - centers, axis=1)
    true_found = eval_visible & found
    error_valid = error[true_found]
    exposed = absent & assess
    has_decoy = np.isfinite(distractor).all(axis=1)
    separated = has_decoy & (absent | (np.linalg.norm(distractor - centers, axis=1) > 2 * radius))
    decoy_distance = np.linalg.norm(predictions - distractor, axis=1)
    wrong_id = found & separated & assess & (decoy_distance <= radius) & (absent | (decoy_distance < error))
    first_wrong = np.flatnonzero(wrong_id)
    return {
        "visible_n": int(eval_visible.sum()), "visible_found": int(true_found.sum()),
        "within_quarter_radius": int((eval_visible & (error <= .25 * radius)).sum()),
        "gross_visible": int((eval_visible & (error > radius)).sum()),
        "error_px_median": np.median(error_valid) if len(error_valid) else None,
        "error_px_p90": np.percentile(error_valid, 90) if len(error_valid) else None,
        "error_radius_median": np.median(error_valid) / radius if len(error_valid) else None,
        "absent_n": int(exposed.sum()), "false_absent": int((exposed & found).sum()),
        "separated_decoy_n": int((separated & assess).sum()), "decoy_assignments": int(wrong_id.sum()),
        "first_decoy_frame": int(first_wrong[0]) if len(first_wrong) else None,
    }


def synthetic_seed(clip):
    before = np.arange(len(clip.frames)) / clip.fps
    possible = np.flatnonzero(clip.visible & (before >= .03) & (before < clip.release_s - .11))
    if not len(possible):
        return None
    index = int(possible[0])
    x, y = clip.center_px[index] + np.array([1., -1.])
    return Seed(index, x, y, round(clip.radius_px))


def synthetic_case(scenario, seed_number, fps, split):
    clip = make_clip(scenario, seed_number, fps=fps)
    seed = synthetic_seed(clip)
    # Пороги HSV зафиксированы по настройкам исторической сцены.
    color = ColorDetector(hsv_lo=(30, 100, 150), hsv_hi=(50, 255, 255), min_area=30)
    loose = ColorDetector(hsv_lo=(30, 75, 150), hsv_hi=(50, 255, 255), min_area=30)
    frames = ((i, i / fps, frame) for i, frame in enumerate(clip.frames))
    assess = np.arange(len(clip.frames)) > seed.frame if seed is not None else np.ones(len(clip.frames), bool)
    rows = []
    for method, (track, seconds) in detect(frames, color, loose, seed).items():
        result = physical(track, fps, 1 / clip.scale_px_per_m)
        position = position_metrics(track, clip.center_px, clip.radius_px, clip.visible,
                                    clip.absent, clip.distractor_px, assess)
        event_times = {"release": clip.release_s, "first": clip.contact1_s,
                       "second": clip.contact2_s, "apex": clip.apex1_s}
        errors, seen = {}, {}
        for event, time in event_times.items():
            estimated = result.get(f"{event}_s")
            errors[f"{event}_error_frames"] = (estimated - time) * fps if estimated is not None else None
            if np.isfinite(time):
                before, after = int(np.floor(time * fps)), int(np.ceil(time * fps))
                seen[f"{event}_visible"] = bool(clip.visible[before] and clip.visible[after])
            else:
                seen[f"{event}_visible"] = False
        targets = {
            "fall_duration_s": clip.contact1_s - clip.release_s,
            "drop_height_m": clip.height_drop_m, "first_bounce_height_m": clip.height_bounce_m,
            "g_m_s2": clip.g_m_s2,
        }
        quantity_errors = {f"{key}_error": result[key] - true if result.get(key) is not None and np.isfinite(true) else None
                           for key, true in targets.items()}
        height_match = {
            f"{key}_within_tolerance": abs(quantity_errors[f"{key}_error"]) <=
            max(2 / clip.scale_px_per_m, .05 * targets[key])
            if quantity_errors[f"{key}_error"] is not None else False
            for key in ("drop_height_m", "first_bounce_height_m")
        }
        unsupported_fall = result["fall_ok"] and (not (seen["release_visible"] and seen["first_visible"])
                                                   or bool(clip.camera_motion))
        unsupported_bounce = result["bounce_ok"] and (unsupported_fall or not
                                                       (seen["second_visible"] and seen["apex_visible"]))
        rows.append({
            "split": split, "scenario": scenario, "seed_number": seed_number, "fps": fps,
            "method": method, "frames": len(track), "detect_ms_per_frame": 1000 * seconds / len(track),
            "anchor_frame": seed.frame if seed else None,
            "input_actions": 2 if seed and method.endswith("_seeded") else 0,
            "anchor_accepted": bool(pd.notna(track.iloc[seed.frame].y_px))
            if seed and method.endswith("_seeded") else None,
            **position, **result, **errors, **seen, **quantity_errors, **height_match,
            **{f"{key}_reference": value for key, value in targets.items()},
            "unsupported_fall": unsupported_fall, "unsupported_bounce": unsupported_bounce,
        })
    return rows


def run_synthetic(out: Path, split: str):
    rows = []
    for group, (seeds, rates) in SYNTHETIC_SPLITS.items():
        if split != "all" and split != group:
            continue
        for scenario in SCENARIOS:
            for fps in rates:
                for seed in seeds:
                    rows.extend(synthetic_case(scenario, seed, fps, group))
            print(f"{group} {scenario}", flush=True)
    pd.DataFrame(rows).to_csv(out / "synthetic.csv", index=False, float_format="%.8g")


def run_ideal(out: Path, split: str):
    """Проверить отбор событий на чистой траектории с известными центрами."""
    rows = []
    for group, (seeds, rates) in SYNTHETIC_SPLITS.items():
        if split != "all" and split != group:
            continue
        for fps in rates:
            for seed in seeds:
                clip = make_clip("clean", seed, fps=fps)
                index = np.arange(len(clip.frames))
                track = pd.DataFrame({
                    "frame": index, "t": index / fps,
                    "x_px": clip.center_px[:, 0], "y_px": clip.center_px[:, 1],
                    "radius_px": clip.radius_px, "confidence": 1.0,
                })
                rows.append({"split": group, "fps": fps, "seed_number": seed,
                             **physical(track, fps, 1 / clip.scale_px_per_m)})
    pd.DataFrame(rows).to_csv(out / "synthetic_ideal.csv", index=False, float_format="%.8g")


def local_color(shot, config):
    color = ColorDetector.from_config(str(config))
    x0, y0, w, h = shot.crop
    a, b, c, d = color.roi
    # Внутренний int в ColorDetector должен дать те же границы при округлении.
    color.roi = ((int(a * shot.width) - x0 + .1) / w, (int(b * shot.height) - y0 + .1) / h,
                 (int(c * shot.width) - x0 + .1) / w, (int(d * shot.height) - y0 + .1) / h)
    return color


def archive_case(shot, cache, labels, old_labels, tracks_out):
    fragment = extract(shot, cache)
    annotations = labels.loc[labels.id == shot.id]
    anchors = annotations.loc[annotations.kind == "anchor"].dropna(subset=["x_tile", "y_tile", "r_tile"])
    x0, y0, width, _ = shot.crop
    factor = width / 200
    seed = None
    if len(anchors):
        anchor, = anchors.itertuples(index=False)
        seed = Seed(shot.anchor_frame, anchor.x_tile * factor, anchor.y_tile * factor,
                    anchor.r_tile * factor)
    color = local_color(shot, CONFIG)
    loose = local_color(shot, CONFIG.with_name("hsv_pixel7_board_s75.json"))
    with VideoReader(str(fragment), shot.fps) as reader:
        tracks = detect(reader.frames(), color, loose, seed)
    reference = []
    rows = []
    for method, (track, seconds) in tracks.items():
        if len(track) != len(shot.pts):
            raise ValueError(f"{shot.id}: длина трека отличается от PTS")
        track = track.assign(x_px=track.x_px + x0, y_px=track.y_px + y0)
        if tracks_out:
            track.to_csv(tracks_out / f"{shot.id}-{method}.csv", index=False)
        result = physical(track, shot.fps, shot.scale)
        pts = physical(track.assign(t=shot.pts), shot.fps, shot.scale)
        common = {"id": shot.id, "split": shot.split, "method": method}
        for mark in annotations.loc[annotations.kind != "anchor"].dropna(subset=["x_tile"]).itertuples(index=False):
            index = reference_frames(shot)[mark.kind]
            x, y = mark.x_tile * factor + x0, mark.y_tile * factor + y0
            prediction = track.iloc[index]
            error_x, error_y = prediction.x_px - x, prediction.y_px - y
            reference.append({**common, "kind": mark.kind, "frame": index, "found": pd.notna(error_y),
                              "error_x_px": error_x, "error_y_px": error_y,
                              "error_px": np.hypot(error_x, error_y), "reading_margin_px": 4 * factor,
                              "radius_px": mark.r_tile * factor})
        for mark in old_labels.loc[old_labels.id == shot.id].itertuples(index=False):
            error = track.iloc[mark.frame].y_px - mark.manual_y_px
            reference.append({**common, "kind": "historical_y", "frame": mark.frame,
                              "found": pd.notna(error), "error_y_px": error,
                              "error_px": abs(error), "reading_margin_px": mark.reading_margin_px})
        target1, target2 = shot.first_contact, shot.second_contact
        first, second = result.get("first_frame"), result.get("second_frame")
        rows.append({
            **common, "source": shot.source.name, "fps": shot.fps, "frames": len(track),
            "detect_ms_per_frame": 1000 * seconds / len(track),
            "anchor_frame": seed.frame if seed else None,
            "input_actions": 2 if seed and method.endswith("_seeded") else 0,
            "anchor_accepted": bool(pd.notna(track.iloc[seed.frame].y_px))
            if seed and method.endswith("_seeded") else None,
            "accepted_first_error_frames": first - target1 if first is not None else None,
            "accepted_second_error_frames": second - target2 if second is not None and target2 is not None else None,
            "first_reference_frame": target1, "second_reference_frame": target2,
            "first_clear_frame": shot.first_clear,
            "all_detections": int(track.y_px.notna().sum()),
            "clear_precontact_pts": shot.first_contact - shot.first_clear,
            "clear_precontact_found": int(track.iloc[shot.first_clear:shot.first_contact].y_px.notna().sum()),
            "pts_fall_ok": pts["fall_ok"], "pts_bounce_ok": pts["bounce_ok"],
            "pts_fall_with_window_ok": pts["fall_with_window_ok"],
            "pts_bounce_with_window_ok": pts["bounce_with_window_ok"],
            "pts_duration_minus_uniform_ms": 1000 * (pts["fall_duration_s"] - result["fall_duration_s"])
            if pts["fall_ok"] and result["fall_ok"] else None,
            **result,
        })
    return rows, reference


def run_archive(out, cache, split, save_tracks):
    labels = pd.read_csv(STUDY / "visual_centers.csv")
    history = pd.read_csv(DOCS / "physics_hand_labels_2026_11_26.csv")
    cache.mkdir(parents=True, exist_ok=True)
    tracks_out = out / "tracks" if save_tracks else None
    if tracks_out:
        tracks_out.mkdir(exist_ok=True)
    rows, reference = [], []
    for shot in load_shots():
        if split != "all" and shot.split != split:
            continue
        results, positions = archive_case(shot, cache, labels, history, tracks_out)
        rows.extend(results)
        reference.extend(positions)
        print(f"{shot.split} {shot.id}", flush=True)
    pd.DataFrame(rows).to_csv(out / "archive.csv", index=False, float_format="%.8g")
    pd.DataFrame(reference).to_csv(out / "archive_coordinates.csv", index=False, float_format="%.8g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", "archive", "synthetic", "ideal"], default="all")
    parser.add_argument("--split", choices=["all", "development", "test"], default="all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--save-tracks", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    if args.dataset in ("all", "synthetic"):
        run_synthetic(args.out, args.split)
    if args.dataset in ("all", "ideal"):
        run_ideal(args.out, args.split)
    if args.dataset in ("all", "archive"):
        run_archive(args.out, args.cache, args.split, args.save_tracks)


if __name__ == "__main__":
    main()
