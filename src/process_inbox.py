"""Обработать каталог видео и выпустить сводку результатов десяти опытов."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import cv2

from src import incline, pendulum
from src.experiments import MODELS, analyze_experiment
from src.result import plot_tracks, result_payload, write_json

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}
SUMMARY_COLUMNS = ("source", "video", "model", "status", "period_s", "g_m_s2", "k_n_m",
                   "valid_frames", "frames", "reason", "report", "acceleration_m_s2", "mu", "result")


def _prefix(video: Path) -> str:
    prefix = re.split(r"[_ -]", video.stem.lower(), maxsplit=1)[0]
    return prefix if prefix in MODELS else ""


def video_metadata(video: Path, notes: dict) -> tuple[str, dict]:
    if not isinstance(notes, dict):
        raise ValueError("Настройки ролика в measurements.json должны быть объектом JSON.")
    options = dict(notes)
    model = options.pop("model", _prefix(video))
    if not isinstance(model, str) or (model and model not in MODELS):
        raise ValueError("Проверьте название модели в measurements.json.")
    if model in ("pendulum", "spring"):
        field, token = ("length_m", "L") if model == "pendulum" else ("mass_kg", "m")
        unit, factor = ("cm", 0.01) if model == "pendulum" else ("g", 0.001)
        match = re.search(rf"(?:^|[_ -]){token}([0-9]+(?:[.,][0-9]+)?){unit}(?=$|[_ -])",
                          video.stem, re.IGNORECASE)
        if match and field not in options:
            options[field] = float(match[1].replace(",", ".")) * factor
    if isinstance(options.get("ruler"), str):
        ruler_path = video.parent / options["ruler"]
        options["ruler"] = json.loads(ruler_path.read_text(encoding="utf-8"))
        if not isinstance(options["ruler"], dict):
            raise ValueError(f"{ruler_path}: настройки линейки должны быть объектом JSON.")
    for field in ("bob_config", "pivot_config", "block_config", "ball_config",
                  "ball1_config", "ball2_config"):
        if options.get(field) is not None:
            options[field] = video.parent / options[field]
    return model, options


def _save_bundle(outdir, video, model, source, track, summary):
    """Сформировать файлы опыта, затем опубликовать новый манифест."""
    destination = outdir / video.name
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".experiment-", dir=outdir) as temporary:
        stage = Path(temporary)
        legacy = summary.get("legacy")
        artifacts = {}
        if legacy is not None:
            native = dict(legacy, source=source)
            save_native = incline.save_result if model == "incline" else pendulum.save_result
            artifacts["legacy_report"] = save_native(stage, track, native).name
        if track is not None:
            track_name = f"{model}_track.csv"
            artifacts["track"] = track_name
            if legacy is None:
                track.to_csv(stage / track_name, index=False)
            plot_path = stage / f"{model}_fit.png"
            if summary.get("plot"):
                plot_tracks(plot_path, track, summary["plot"])
            if plot_path.is_file():
                artifacts["plot"] = plot_path.name
        manifest = write_json(stage / "result.json", result_payload(video, model, source, summary, artifacts))
        for path in stage.iterdir():
            if path != manifest:
                path.replace(destination / path.name)
        result_path = destination / manifest.name
        manifest.replace(result_path)
    return (destination / artifacts.get("legacy_report", "result.json"), result_path)


def process_video(video: Path, outdir: Path, source: str, notes: dict) -> dict:
    model = _prefix(video) or None
    track = None
    try:
        model, options = video_metadata(video, notes)
        if model:
            track, summary = analyze_experiment(video, model, **options)
        else:
            summary = {"status": "needs_model", "reason": "Укажите опыт в имени файла или в замерах."}
        report_path, result_path = _save_bundle(outdir, video, model or None, source, track, summary)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, cv2.error) as exc:
        summary = {"status": "error", "reason": str(exc)}
        report_path, result_path = _save_bundle(outdir, video, model or None, source, None, summary)

    quantities = summary.get("quantities", {})

    def value(key):
        return quantities.get(key, {}).get("value")

    return {
        "video": video.name, "source": source, "model": model, "status": summary["status"],
        "period_s": value("period_s"), "g_m_s2": value("g_m_s2"), "k_n_m": value("stiffness_n_m"),
        "acceleration_m_s2": value("acceleration_m_s2"), "mu": value("mu"),
        "valid_frames": summary.get("valid_frames"), "frames": summary.get("frames"),
        "reason": summary.get("reason", ""), "report": str(report_path.relative_to(outdir)),
        "result": str(result_path.relative_to(outdir)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inbox", type=Path, default=Path("data/videos/inbox"))
    parser.add_argument("--outdir", type=Path, default=Path("data/results/inbox"))
    parser.add_argument("--source", choices=("recorded", "synthetic"), default="recorded")
    args = parser.parse_args()
    if not args.inbox.is_dir():
        parser.error(f"Каталог с исходниками не найден: {args.inbox}")

    settings_path = args.inbox / "measurements.json"
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.is_file() else {}
    except (OSError, ValueError) as exc:
        parser.error(f"Не удалось прочитать замеры: {exc}")
    if not isinstance(settings, dict):
        parser.error("В measurements.json нужен объект с именами видео в качестве ключей.")

    videos = sorted(path for path in args.inbox.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES)
    args.outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for video in videos:
        row = process_video(video, args.outdir, args.source, settings.get(video.name, {}))
        rows.append(row)
        print(f"{video.name} — {row['status']}. {row.get('reason', '')}", flush=True)
    summary_path = args.outdir / "summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Видеозаписей: {len(videos)}. Сводка в {summary_path}")


if __name__ == "__main__":
    main()
