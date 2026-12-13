"""calibration — перевод трека px -> метры + оценка погрешности масштаба.

Общий интерфейс (DECISIONS §4): калибровка берёт трек в пикселях и добавляет
колонки `x_m, y_m`, а также сообщает относительную погрешность масштаба
(пойдёт в бюджет Δg на этапе 5). Реализации подключаются по имени режима.

Ось **Y направлена вверх** (физически): пиксельная y растёт вниз, поэтому в
метрических координатах её инвертируем. Для физики важны масштаб и форма
траектории, а не начало координат.

Режимы:
  ball_custom / ball_standard — масштаб из известного диаметра мяча и его
      видимого радиуса (медиана по кадрам, отсев дрейфа).
  a4_sheet — гомография по 4 углам листа А4 (0.210 × 0.297 м).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd

A4_W_M = 0.210
A4_H_M = 0.297


@dataclass
class CalibrationResult:
    df: pd.DataFrame                 # исходный трек + колонки x_m, y_m
    mode: str
    rel_uncertainty: float          # относительная погрешность масштаба
    scale_m_per_px: float | None = None  # для изотропных режимов (ball_*)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        s = f"калибровка [{self.mode}]  δмасштаб ≈ {self.rel_uncertainty*100:.1f}%"
        if self.scale_m_per_px:
            s += f"  масштаб = {self.scale_m_per_px*1000:.4f} мм/px"
        return s


def calibrate_ball(df: pd.DataFrame, diameter_mm: float,
                   diameter_unc_mm: float = 1.0) -> CalibrationResult:
    """ball_custom: масштаб из измеренного диаметра мяча и видимого радиуса.

    diameter_mm — измеренный диаметр (валидация 30..300 мм).
    diameter_unc_mm — погрешность измерения (по умолчанию ±1 мм).
    """
    if not (30.0 <= diameter_mm <= 300.0):
        raise ValueError(f"диаметр {diameter_mm} мм вне разумного диапазона 30..300")

    r = df["radius_px"].dropna().values
    if len(r) == 0:
        raise ValueError("в треке нет ни одного радиуса (мяч не найден)")
    med = float(np.median(r))

    notes = []
    spread = (np.percentile(r, 95) - np.percentile(r, 5)) / med
    if spread > 0.05:
        notes.append(f"видимый радиус мяча плавает на {spread*100:.0f}% (>5%): "
                     "возможно, движение не строго в плоскости кадра")

    diameter_px = 2.0 * med
    scale = (diameter_mm / 1000.0) / diameter_px    # м на пиксель

    # погрешность масштаба: измерение диаметра (Δd/d) и пиксельная
    # неопределённость радиуса (~1 px на диаметр) — складываем квадратично.
    rel = float(np.hypot(diameter_unc_mm / diameter_mm, 1.0 / diameter_px))

    out = df.copy()
    out["x_m"] = df["x_px"] * scale
    out["y_m"] = -df["y_px"] * scale                # Y вверх
    return CalibrationResult(out, "ball_custom", rel, scale, notes)


def calibrate_a4(df: pd.DataFrame, corners_px, click_unc_px: float = 2.5,
                 gap_m: float = 0.0, camera_dist_m: float | None = None
                 ) -> CalibrationResult:
    """a4_sheet: гомография по 4 углам листа А4.

    corners_px — 4 угла в порядке TL, TR, BR, BL (левый верхний по часовой).
    Метрически лист: ширина 0.210 м, высота 0.297 м, Y вверх.

    Поправка на параллакс (gap_m, camera_dist_m): лист висит на стене, а объект
    движется НА gap_m БЛИЖЕ к камере. Ближе объект -> он крупнее в кадре, поэтому
    масштаб стены завышает его перемещения. Истинные метры = метры_по_стене *
    (D - gap) / D, где D — расстояние камера-стена. Это чистая геометрия
    подобных треугольников (модель камеры-обскуры).
    """
    src = np.array(corners_px, np.float32)
    if src.shape != (4, 2):
        raise ValueError("нужно ровно 4 угла (x, y) в порядке TL, TR, BR, BL")
    # Y вверх: TL->(0,H), TR->(W,H), BR->(W,0), BL->(0,0)
    dst = np.array([[0, A4_H_M], [A4_W_M, A4_H_M], [A4_W_M, 0], [0, 0]], np.float32)
    H = cv2.getPerspectiveTransform(src, dst)

    out = df.copy()
    out["x_m"] = np.nan
    out["y_m"] = np.nan
    valid = df["x_px"].notna().values
    if valid.any():
        pts = df.loc[valid, ["x_px", "y_px"]].values.astype(np.float32)
        tp = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)
        out.loc[valid, "x_m"] = tp[:, 0]
        out.loc[valid, "y_m"] = tp[:, 1]

    notes = []
    # поправка на параллакс: объект ближе стены на gap_m
    if gap_m and camera_dist_m:
        k = (camera_dist_m - gap_m) / camera_dist_m
        out["x_m"] = out["x_m"] * k
        out["y_m"] = out["y_m"] * k
        notes.append(f"параллакс: объект на {gap_m*100:.1f} см ближе стены "
                     f"(камера {camera_dist_m:.2f} м) -> масштаб x{k:.4f} "
                     f"({(1-k)*100:.1f}% поправка)")

    # погрешность масштаба ~ клик(px) / размер листа(px).
    top = np.linalg.norm(src[0] - src[1])
    bottom = np.linalg.norm(src[2] - src[3])
    side_px = (top + bottom) / 2.0
    rel = float(click_unc_px / side_px)
    if gap_m and camera_dist_m:
        # неопределённость самого зазора (± половина зазора) — тоже в бюджет
        rel = float(np.hypot(rel, 0.5 * gap_m / camera_dist_m))

    # контроль качества кликов: соотношение сторон четырёхугольника vs А4
    left = np.linalg.norm(src[0] - src[3])
    right = np.linalg.norm(src[1] - src[2])
    ratio = side_px / ((left + right) / 2.0)
    dev = abs(ratio - A4_W_M / A4_H_M) / (A4_W_M / A4_H_M)
    if dev > 0.05:
        notes.append(f"соотношение сторон кликнутого листа отличается от А4 на "
                     f"{dev*100:.0f}% (перспектива, смятый угол или неточный клик)")
    return CalibrationResult(out, "a4_sheet", rel, None, notes)


def calibrate_ruler(df: pd.DataFrame, p1_px, p2_px, length_m: float,
                    length_unc_m: float = 0.002, click_unc_px: float = 1.5
                    ) -> CalibrationResult:
    """ruler_2point: масштаб по эталонному отрезку известной длины.

    Два клика по делениям рулетки/линейки, между которыми length_m метров.
    Масштаб равномерный (никакой экстраполяции гомографии), а если эталон стоит
    В ПЛОСКОСТИ движения — нет и параллакса. Для вертикального падения это
    самый устойчивый режим.
    """
    if length_m <= 0:
        raise ValueError("длина эталона должна быть > 0")
    d_px = float(np.hypot(p2_px[0] - p1_px[0], p2_px[1] - p1_px[1]))
    if d_px < 20:
        raise ValueError(f"отрезок слишком короткий в кадре ({d_px:.0f} px)")
    scale = length_m / d_px

    out = df.copy()
    out["x_m"] = df["x_px"] * scale
    out["y_m"] = -df["y_px"] * scale                # Y вверх

    # погрешность: измерение длины + два клика (квадратично)
    rel = float(np.hypot(length_unc_m / length_m, np.sqrt(2) * click_unc_px / d_px))
    notes = [f"эталон {length_m*100:.1f} см = {d_px:.1f} px"]
    if d_px < 200:
        notes.append("эталон занимает мало пикселей — точность масштаба снижена, "
                     "лучше взять отрезок подлиннее")
    return CalibrationResult(out, "ruler_2point", rel, scale, notes)


def calibrate_aruco(df: pd.DataFrame, frame, side_m: float,
                    side_unc_m: float = 0.0005,
                    dict_name: str = "DICT_4X4_50") -> CalibrationResult:
    """aruco: масштаб по напечатанному маркеру известной стороны.

    Углы маркера находятся АВТОМАТИЧЕСКИ и субпиксельно (ошибки клика нет).
    Если маркеров несколько и они расставлены вдоль траектории — считаем масштаб
    по каждому и проверяем его постоянство: разброс сразу покажет, что эталон
    не в плоскости движения или есть перспектива.
    """
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    try:                                     # OpenCV >= 4.7
        detector = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
        corners, ids, _ = detector.detectMarkers(gray)
    except AttributeError:                   # старый API
        corners, ids, _ = cv2.aruco.detectMarkers(gray, d)

    if ids is None or len(ids) == 0:
        raise ValueError("маркер ArUco не найден в кадре "
                         "(проверь освещение, резкость и что печатали тот словарь)")

    scales, notes = [], []
    for c, i in zip(corners, ids.flatten()):
        p = c.reshape(4, 2)
        sides = [float(np.linalg.norm(p[k] - p[(k + 1) % 4])) for k in range(4)]
        side_px = float(np.mean(sides))
        scales.append(side_m / side_px)
        notes.append(f"маркер id={i}: сторона {side_px:.1f} px "
                     f"-> {side_m / side_px * 1000:.4f} мм/px")

    scale = float(np.median(scales))
    if len(scales) > 1:
        spread = (max(scales) - min(scales)) / scale
        notes.append(f"разброс масштаба между маркерами: {spread*100:.1f}%")
        if spread > 0.05:
            notes.append("разброс > 5%: маркеры на разной глубине или сильная "
                         "перспектива — масштаб по кадру непостоянен")

    out = df.copy()
    out["x_m"] = df["x_px"] * scale
    out["y_m"] = -df["y_px"] * scale
    side_px_med = side_m / scale
    rel = float(np.hypot(side_unc_m / side_m, 1.0 / side_px_med))
    return CalibrationResult(out, "aruco", rel, scale, notes)


def load_ruler(path: str):
    with open(path) as f:
        c = json.load(f)
    return (c["points_px"][0], c["points_px"][1], c["length_m"],
            c.get("length_unc_m", 0.002))


def save_corners(path: str, video: str, corners_px) -> None:
    with open(path, "w") as f:
        json.dump({"video": video, "order": "TL,TR,BR,BL",
                   "corners_px": [[float(x), float(y)] for x, y in corners_px]},
                  f, ensure_ascii=False, indent=2)


def load_corners(path: str):
    with open(path) as f:
        return json.load(f)["corners_px"]
