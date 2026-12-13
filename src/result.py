"""Версионированный результат опыта для пакетной обработки и интерфейса."""
from __future__ import annotations

import json
from math import hypot, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

SCHEMA_VERSION = 1


def quantity(value: float, unit: str, components: dict | None = None) -> dict:
    """Именованные абсолютные стандартные неопределённости в единицах величины."""
    value = float(value)
    components = {name: None if sigma is None else float(sigma)
                  for name, sigma in (components or {}).items()}
    known = [sigma for sigma in components.values() if sigma is not None]
    if not isfinite(value) or any(not isfinite(sigma) or sigma < 0 for sigma in known):
        raise ValueError("Результат или вклад в неопределённость вне численного диапазона.")
    partial = hypot(*known) if known else None
    if partial is not None and not isfinite(partial):
        raise ValueError("Суммарная неопределённость вне численного диапазона.")
    return {
        "value": value, "unit": unit,
        "standard_uncertainty": partial if len(known) == len(components) else None,
        "known_uncertainty": partial, "uncertainty_components": components,
    }


def result_payload(video: Path, model: str | None, source: str, summary: dict,
                   artifacts: dict) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "video": video.name, "model": model, "source": source,
        "status": summary["status"], "reason": summary.get("reason", ""),
        "quantities": summary.get("quantities", {}),
        "time": {
            "fps": summary.get("fps"), "container_fps": summary.get("container_fps"),
            "fps_source": summary.get("fps_source"), "basis": "frame_index / fps (CFR)",
            "fps_rel_unc": summary.get("fps_rel_unc"),
            "start_s": summary.get("start_s"), "end_s": summary.get("end_s"),
            "start_frame": summary.get("start_frame"),
            "end_frame_exclusive": summary.get("end_frame_exclusive"),
        },
        "tracking": {"frames": summary.get("frames", 0), "valid_frames": summary.get("valid_frames", 0)},
        "calibration": summary.get("calibration"),
        "warnings": summary.get("warnings", []),
        "diagnostics": summary.get("diagnostics", {}),
        "artifacts": artifacts,
    }


def write_json(path: Path, payload: dict) -> Path:
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(text)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def plot_tracks(path: Path, track, series) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 3 * len(series)), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(series), 1, sharex=True, squeeze=False)[:, 0]
    for axis, (observed, fitted, label, *line_labels) in zip(axes, series):
        axis.plot(track.t, track[observed], ".", ms=3, label="Детекции")
        if line_labels:
            line = track.dropna(subset=[fitted])
            axis.plot(line.t, line[fitted], label=line_labels[0])
        else:
            axis.plot(track.t, track[fitted], label="Подгонка")
        axis.set_ylabel(label)
        axis.grid(alpha=.25)
        axis.legend()
    axes[-1].set_xlabel("Время съёмки, с")
    figure.savefig(path, dpi=140)
