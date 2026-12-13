"""Рассчитать e по первым двум отскокам с проверенными границами."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from docs.shooting.physics_board_2026_11_26 import playback_times
from src.physics import CONTACT_TRIM_S, MIN_POINTS, fit_constant_acceleration


def observe_flight(track: pd.DataFrame, first: int, last: int,
                   scale_m_px: float) -> tuple[bool, float | None]:
    """Проверить непрерывность трека и оценить высоту над уровнем касания."""
    observed = track.loc[first:last].dropna(subset=["y_px"])
    if observed.empty or observed.index[0] != first or observed.index[-1] != last:
        return False, None
    if np.any(np.diff(observed.index) > 2):
        return False, None
    t0, t1 = track.loc[[first, last], "t"]
    interior = observed.loc[(observed.t > t0 + CONTACT_TRIM_S) &
                            (observed.t < t1 - CONTACT_TRIM_S)]
    if len(interior) < MIN_POINTS:
        return True, None
    # Положение центра в момент касания может меняться между концами полёта,
    # например при укатывании мяча. Вычитаем линейный уровень двух касаний.
    floor_px = np.interp(interior.t, [t0, t1], track.loc[[first, last], "y_px"])
    fit = fit_constant_acceleration(interior.t, (floor_px - interior.y_px) * scale_m_px)
    a, v = fit.acceleration_m_s2, fit.velocity_m_s
    if a >= 0 or not interior.t.iloc[0] < fit.t_ref_s - v / a < interior.t.iloc[-1]:
        return True, None
    height = fit.position_m - v ** 2 / (2 * a)
    return True, height if height > 0 else None


def main() -> None:
    results = Path("data/results/physics-board-2026-11-26/all-drops")
    source_dir = Path("data/videos/26,11,26")
    shots = pd.read_csv(source_dir / "intervals.csv").set_index("id")
    folder = Path(__file__).parent
    first = pd.read_csv(folder / "physics_flight_windows_2026_11_26.csv").set_index("id")
    later = pd.read_csv(folder / "physics_bounce_windows_2026_11_26.csv").set_index("id")
    if not later.index.is_unique or set(later.index) != set(shots.index):
        raise ValueError("нужна одна строка границ отскоков для каждого сброса")

    ruler = pd.read_csv(folder / "calibration_recheck_2026_11_26.csv")
    pts_by_source = {name: playback_times(source_dir / name) for name in shots.исходник.unique()}
    summary = []
    for drop, shot in shots.iterrows():
        fps = int(shot["fps_съёмки_тег"])
        i0 = int(first.at[drop, "contact_frame"])
        raw_i1, raw_i2 = later.loc[drop, ["second_contact_frame", "third_contact_frame"]]
        i1 = int(raw_i1) if pd.notna(raw_i1) else None
        i2 = int(raw_i2) if pd.notna(raw_i2) else None
        track = pd.read_csv(results / drop / "track.csv").set_index("frame")
        lo, hi = shot["начало_воспроизведения_с"], shot["конец_воспроизведения_с"]
        pts = pts_by_source[shot.исходник]
        pts = pts[(lo <= pts) & (pts < hi)]
        if not np.array_equal(track.index, np.arange(len(pts))):
            raise ValueError(f"{drop}: трек и PTS не совпадают по кадрам")
        if (i1 is not None and not 0 <= i0 < i1 < len(track) or
                i2 is not None and (i1 is None or not i1 < i2 < len(track))):
            raise ValueError(f"{drop}: некорректные границы отскоков")
        # Тот же кадр эталона, что при анализе первого падения.
        candidates = ruler.loc[ruler.fps == fps].dropna(subset=["ruler_mm_px"])
        row = candidates.loc[(candidates.ruler_mm_px - candidates.ruler_mm_px.median()).abs().idxmin()]
        scale_m_px = 0.5 / (row.bottom_y - row.top_y)
        result = {
            "id": drop, "fps": fps, "first_contact_frame": i0,
            "second_contact_frame": i1, "third_contact_frame": i2,
            "height1_m": None, "height2_m": None, "e_height": None,
            "e_contact_nominal": None, "e_contact_pts": None,
            "e_if_contacts_shifted_min": None, "e_if_contacts_shifted_max": None,
            "note": later.at[drop, "note"],
        }
        if i1 is not None:
            first_observed, result["height1_m"] = observe_flight(track, i0, i1, scale_m_px)
            if i2 is not None:
                second_observed, result["height2_m"] = observe_flight(track, i1, i2, scale_m_px)
                if first_observed and second_observed:
                    d1, d2 = i1 - i0, i2 - i1
                    result["e_contact_nominal"] = d2 / d1
                    result["e_contact_pts"] = (pts[i2] - pts[i1]) / (pts[i1] - pts[i0])
                    result["e_if_contacts_shifted_min"] = (d2 - 2) / (d1 + 2)
                    result["e_if_contacts_shifted_max"] = (d2 + 2) / (d1 - 2)
                    h1, h2 = result["height1_m"], result["height2_m"]
                    if h1 is not None and h2 is not None:
                        result["e_height"] = np.sqrt(h2 / h1)
        summary.append(result)

    out = results / "first_two_bounces.csv"
    pd.DataFrame(summary).to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
