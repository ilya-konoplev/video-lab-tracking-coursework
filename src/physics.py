"""physics — физический анализ трека в метрах (Этап 5).

Вход: трек `track_m.csv` с колонками `t` (с) и `y_m` (м, ось Y вверх); кадры без
детекции — NaN. Что делаем:

  1. Находим отскоки — локальные минимумы высоты мяча (касания пола).
  2. Режем трек на участки свободного полёта. Кадры рядом с касанием пола
     выбрасываем: там мяч сминается и смазан, это уже не свободный полёт.
  3. На каждом участке подгоняем параболу y = c0 + c1·τ + c2·τ²
     (τ = t − середина участка). Ускорение = 2·c2, значит g = −2·c2.
  4. Сводим g по участкам и считаем бюджет погрешностей Δg:
       статистика подгонки + масштаб (калибровка) + время (частота кадров).
  5. По полным полётам «пол → пол» считаем высоты отскоков и коэффициент
     восстановления e по одной траектории двумя способами:
       по высотам  e = √(h₂/h₁)        — общий множитель масштаба сокращается;
       по времени  e = T₂/T₁           — при одинаковом g на обоих полётах:
         скорость отрыва v = g·T/2, поэтому e = v₂/v₁ = T₂/T₁.

Запуск:
  uv run python -m src.physics data/results/1080-240fps/track_m.csv
Погрешность масштаба берётся из `calib.json`, который пишет `src.calibrate`
рядом с `track_m.csv` (или задаётся флагом --scale-unc).
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

# --- Пороги (физический смысл каждого — в комментарии) ---
MIN_POINTS = 8               # меньше точек — параболу не подгоняем
BOUNCE_PROMINENCE_M = 0.01   # «ямка» мельче 1 см — шум, а не отскок
BOUNCE_SEPARATION_S = 0.05   # минимальный интервал между касаниями
RELEASE_DROP_M = 0.02        # падение считаем с момента, когда мяч ушёл на 2 см ниже руки
CONTACT_TRIM_S = 0.01        # ±10 мс вокруг касания пола выбрасываем (смятие, смаз)
FLOOR_MARGIN_M = 0.005       # точки ниже «уровень пола + 5 мм» тоже выбрасываем
                             # (касание, катание по полу в конце ролика)


@dataclass
class Flight:
    """Один участок свободного полёта."""
    kind: str                 # "падение" (из руки) | "отскок" (пол→пол) | "хвост"
    t0: float                 # начало и конец участка, с
    t1: float
    n: int                    # точек в подгонке
    g: float                  # g по этому участку, м/с²
    g_err: float              # его стандартная ошибка из подгонки
    rms_mm: float             # СКО отклонений точек от параболы, мм
    complete: bool            # полёт целиком «пол → пол»
    height_m: float | None = None    # высота подъёма центра мяча над уровнем касания
    duration_s: float | None = None  # время полёта «пол → пол» по параболе


@dataclass
class GResult:
    g: float                  # итоговое g, м/с²
    stat: float               # вклад статистики (разброс точек вокруг парабол)
    scale: float              # вклад калибровки масштаба
    time: float               # вклад неточности частоты кадров
    total: float              # √(stat² + scale² + time²) по учтённым вкладам
    n_flights: int


@dataclass
class BounceResult:
    heights_m: list[float]           # h0 (сброс), h1, h2, … — над уровнем касания
    e_by_height: list[float]         # √(h_{i+1}/h_i) для соседних высот
    e_by_time: list[float]           # T_{i+1}/T_i для соседних полных полётов
    e_height: float | None           # среднее по e_by_height
    e_height_err: float | None       # разброс (ст. отклонение), если значений ≥ 2
    e_time: float | None
    e_time_err: float | None


@dataclass
class PhysicsResult:
    fps: float
    flights: list[Flight]
    g: GResult | None
    bounces: BounceResult
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- подгонка

@dataclass
class AccelerationFit:
    t_ref_s: float
    position_m: float
    velocity_m_s: float
    acceleration_m_s2: float
    acceleration_err_m_s2: float
    rms_m: float


@dataclass
class PeriodFit:
    t_ref_s: float
    period_s: float
    amplitude: float
    phase_rad: float
    offset: float
    rms: float


def _fit_samples(t: np.ndarray, coordinate: np.ndarray, min_points: int):
    t, coordinate = np.asarray(t, dtype=float), np.asarray(coordinate, dtype=float)
    if t.ndim != 1 or t.shape != coordinate.shape:
        raise ValueError("время и координата должны быть одномерными массивами одинаковой длины")
    valid = np.isfinite(t) & np.isfinite(coordinate)
    t, coordinate = t[valid], coordinate[valid]
    if len(t) < min_points:
        raise ValueError(f"для подгонки нужно не менее {min_points} точек")
    if np.any(np.diff(t) <= 0):
        raise ValueError("время должно строго возрастать")
    return t, coordinate


def fit_constant_acceleration(t: np.ndarray, position_m: np.ndarray) -> AccelerationFit:
    """Подгонка s = s₀ + v₀·τ + a·τ²/2 на выбранном участке, τ = t − t_ref.

    Координата задаёт направление оси. Ошибка a получена из ковариации МНК.
    """
    t, position_m = _fit_samples(t, position_m, min_points=4)
    t_ref = float(t.mean())
    tau = t - t_ref
    coef, cov = np.polyfit(tau, position_m, 2, cov=True)
    c2, c1, c0 = map(float, coef)
    rms = float(np.sqrt(np.mean((position_m - np.polyval(coef, tau)) ** 2)))
    return AccelerationFit(t_ref, c0, c1, 2 * c2, 2 * float(np.sqrt(cov[0, 0])), rms)


def fit_parabola(t: np.ndarray, y: np.ndarray):
    """Подгонка для оси Y вверх. Возвращает коэффициенты, t_ref, g, σg и СКО в мм."""
    fit = fit_constant_acceleration(t, y)
    coef = np.array([fit.acceleration_m_s2 / 2, fit.velocity_m_s, fit.position_m])
    return coef, fit.t_ref_s, -fit.acceleration_m_s2, fit.acceleration_err_m_s2, fit.rms_m * 1000


def fit_period(t: np.ndarray, relative_position: np.ndarray) -> PeriodFit:
    """Подгонка c + A·cos(2π(t − t_ref)/T + φ) для одного устойчивого колебания.

    Вход — координата груза относительно подвеса (например, x груза минус x
    подвеса). FFT даёт начальную частоту на равномерной сетке. Уточнение
    синусоидой использует только исходные измерения с их временем.
    """
    t, position = _fit_samples(t, relative_position, min_points=8)
    if np.ptp(position) == 0:
        raise ValueError("координата постоянна, период определить невозможно")

    tau = t - t[0]
    duration = float(tau[-1])
    grid = np.linspace(0, duration, len(tau))
    dt = float(grid[1])
    uniform = np.interp(grid, tau, position)
    window = np.hanning(len(grid))
    spectrum = np.abs(np.fft.rfft((uniform - np.average(uniform, weights=window)) * window))
    frequencies = np.fft.rfftfreq(len(grid), dt)
    # Первую ненулевую гармонику учитываем при поиске: её максимум может
    # означать, что записан только один цикл или медленный дрейф.
    peak = np.argmax(spectrum[1:]) + 1
    if peak == 1:
        raise ValueError("для оценки периода запишите не менее двух колебаний")

    frequency_step = float(frequencies[1])
    lower = max(2 / duration, frequencies[peak] - frequency_step)
    upper = min(0.5 / dt, frequencies[peak] + frequency_step)
    if lower >= upper:
        raise ValueError("частота за пределами диапазона измерения")

    def fit_at(frequency: float):
        angle = 2 * np.pi * frequency * tau
        basis = np.column_stack((np.cos(angle), np.sin(angle), np.ones(len(tau))))
        coef = np.linalg.lstsq(basis, position, rcond=None)[0]
        mse = np.mean((position - basis @ coef) ** 2)
        return coef, float(mse)

    result = minimize_scalar(lambda f: fit_at(f)[1], bounds=(lower, upper), method="bounded",
                             options={"xatol": frequency_step * 1e-5})
    if not result.success:
        raise ValueError("не удалось уточнить период по синусоиде")
    (cos_coef, sin_coef, offset), mse = fit_at(result.x)
    return PeriodFit(float(t[0]), 1 / float(result.x), float(np.hypot(cos_coef, sin_coef)),
                     float(np.arctan2(-sin_coef, cos_coef)), float(offset), float(np.sqrt(mse)))


def find_bounces(t: np.ndarray, y: np.ndarray, fps: float) -> np.ndarray:
    """Индексы касаний пола = локальные минимумы высоты.

    find_peaks ищет максимумы, поэтому ищем их у −y. «prominence» отсекает
    дрожание на 1–2 мм, «distance» — два минимума ближе 50 мс друг к другу.
    """
    distance = max(1, int(BOUNCE_SEPARATION_S * fps))
    idx, _ = find_peaks(-y, prominence=BOUNCE_PROMINENCE_M, distance=distance)
    return idx


def derivatives(df: pd.DataFrame, window_s: float = 0.05) -> pd.DataFrame:
    """Скорость и ускорение по треку: фильтр Савицкого–Голея.

    Простая разность соседних кадров усиливает шум детектора в fps раз (для
    ускорения — в fps² раз). Фильтр Савицкого–Голея в окне ~50 мс подгоняет
    к точкам маленькую параболу и берёт её производную — это и сглаживание, и
    дифференцирование сразу. Нужно для графиков v(t), a(t) (этап 6);
    g считаем НЕ отсюда, а подгонкой параболы на целом участке полёта.
    Возвращает копию трека с колонками vx, vy (м/с) и ay (м/с²).
    """
    from scipy.signal import savgol_filter

    d = df.dropna(subset=["y_m"]).reset_index(drop=True).copy()
    dt = float(np.median(np.diff(d["t"])))
    win = max(5, int(round(window_s / dt)) | 1)        # нечётное окно, ≥ 5 точек
    win = min(win, len(d) - (1 - len(d) % 2))          # не длиннее трека
    if win < 5:
        raise ValueError("слишком короткий трек для производных")
    for col, out in (("x_m", "vx"), ("y_m", "vy")):
        d[out] = savgol_filter(d[col], win, 2, deriv=1, delta=dt)
    d["ay"] = savgol_filter(d["y_m"], win, 2, deriv=2, delta=dt)
    return d


# ---------------------------------------------------------------- анализ

def analyze(df: pd.DataFrame, scale_rel_unc: float = 0.0,
            fps_rel_unc: float = 0.0, *,
            fall_start_s: float | None = None,
            first_contact_s: float | None = None) -> PhysicsResult:
    """Оценить падение и отскоки, при необходимости по просмотренным границам."""
    d = df.dropna(subset=["y_m"]).reset_index(drop=True)
    t = d["t"].to_numpy(float)
    y = d["y_m"].to_numpy(float)
    if len(t) < 2:
        raise ValueError("для анализа нужны хотя бы два кадра с координатами мяча")
    fps = float(1.0 / np.median(np.diff(df["t"])))
    notes: list[str] = []

    b = find_bounces(t, y, fps)
    if first_contact_s is not None:
        if not t[0] < first_contact_s <= t[-1]:
            raise ValueError("первое касание должно быть внутри трека")
        contact = int(np.argmin(np.abs(t - first_contact_s)))
        if abs(t[contact] - first_contact_s) > 0.5 / fps or contact == 0:
            raise ValueError("в указанное время первого касания нет подходящего кадра с детекцией")
        b = np.r_[contact, b[t[b] >= t[contact] + BOUNCE_SEPARATION_S]]
        notes.append(f"первое касание указано вручную: {t[contact]:.3f} с")
    y_floor = float(np.median(y[b])) if len(b) else None   # центр мяча в момент касания
    trim = CONTACT_TRIM_S

    def select(lo_t: float, hi_t: float) -> np.ndarray:
        """Маска точек участка: внутри (lo_t, hi_t) и не у самого пола."""
        m = (t > lo_t) & (t < hi_t)
        if y_floor is not None:
            m &= y > y_floor + FLOOR_MARGIN_M
        return m

    flights: list[Flight] = []

    # --- 1. Падение из руки: от начала ролика до первого касания.
    end_t = t[b[0]] - trim if len(b) else t[-1] + 1
    first = t < end_t
    y_top = float(y[first].max()) if first.any() else float(y[0])
    if fall_start_s is None:
        m = first & (y < y_top - RELEASE_DROP_M)
    else:
        if not t[0] <= fall_start_s < min(end_t, t[-1]):
            raise ValueError("начало свободного полёта должно быть в треке до первого касания")
        m = first & (t >= fall_start_s)
        notes.append(f"начало свободного полёта указано вручную: {fall_start_s:.3f} с")
    if y_floor is not None:
        m &= y > y_floor + FLOOR_MARGIN_M
    if m.sum() >= MIN_POINTS:
        _, _, g, ge, rms = fit_parabola(t[m], y[m])
        flights.append(Flight("падение", float(t[m][0]), float(t[m][-1]),
                              int(m.sum()), g, ge, rms, complete=False))

    def continuous_between(lo_t: float, hi_t: float) -> bool:
        observed = t[(t >= lo_t) & (t <= hi_t)]
        if np.any(np.diff(observed) > 2.5 / fps):
            notes.append(f"{lo_t:.3f}–{hi_t:.3f} с: пропуск нескольких кадров внутри полёта")
            return False
        return True

    # --- 2. Полные полёты между соседними касаниями.
    def fit_full_flight(m: np.ndarray, lo_t: float, hi_t: float) -> Flight | None:
        """Полёт «пол → пол»: g, высота подъёма и время полёта по параболе."""
        if m.sum() < MIN_POINTS or not continuous_between(lo_t, hi_t):
            return None
        flight_t = t[m]
        coef, tm, g, ge, rms = fit_parabola(flight_t, y[m])
        c2, c1, c0 = coef
        # время «пол → пол»: расстояние между корнями параболы на уровне касания
        disc = c1 ** 2 - 4 * c2 * (c0 - y_floor)
        t0, t1 = float(flight_t[0]), float(flight_t[-1])
        if g <= 0 or disc <= 0 or not t0 < tm - c1 / (2 * c2) < t1:
            notes.append(f"{t0:.3f}–{t1:.3f} с: участок не описывает полный отскок")
            return None
        apex = c0 - c1 ** 2 / (4 * c2)
        return Flight("отскок", t0, t1, len(flight_t), g, ge, rms, complete=True,
                      height_m=float(apex - y_floor), duration_s=float(np.sqrt(disc) / abs(c2)))

    full_flights: list[Flight | None] = []
    for lo_t, hi_t in zip(t[b], t[b[1:]]):
        m = select(lo_t + trim, hi_t - trim)
        full_flights.append(fit_full_flight(m, lo_t, hi_t))
    flights.extend(flight for flight in full_flights if flight is not None)

    # --- 3. Хвост после последнего найденного касания.
    # Если после него мяч ещё раз долетел до пола и остался лежать (или укатился),
    # последнее касание не выглядит «ямкой» и find_peaks его не видит. Такой полёт
    # всё равно полный: он начался у пола и закончился у пола.
    if len(b):
        lo_t = t[b[-1]]
        m = select(lo_t + trim, t[-1] + 1)
        if m.sum() >= MIN_POINTS:
            last_t = t[m][-1]
            landed = t[(t > last_t) & (y <= y_floor + FLOOR_MARGIN_M)]
            if len(landed):
                last_flight = fit_full_flight(m, lo_t, landed[0])
                full_flights.append(last_flight)
                if last_flight is not None:
                    flights.append(last_flight)
            elif continuous_between(lo_t, last_t):
                _, _, g, ge, rms = fit_parabola(t[m], y[m])
                flights.append(Flight("хвост", float(t[m][0]), float(last_t),
                                      int(m.sum()), g, ge, rms, complete=False))

    if not flights:
        notes.append("не найдено ни одного участка полёта длиннее "
                     f"{MIN_POINTS} кадров — g не вычислить")

    g_res = _combine_g(flights, scale_rel_unc, fps_rel_unc, notes)
    h0 = None
    if y_floor is not None and any(f.kind == "падение" and f.g > 0 for f in flights):
        h0 = y_top - y_floor
    bounces = _bounces(full_flights, h0)
    if not len(b):
        notes.append("отскоки не найдены — e не вычислить")
    if fps_rel_unc == 0:
        notes.append("вклад погрешности частоты кадров в Δg не учтён (Δfps = 0)")
    return PhysicsResult(fps, flights, g_res, bounces, notes)


def _combine_g(flights, scale_rel_unc, fps_rel_unc, notes) -> GResult | None:
    """Взвешенное среднее g по участкам + бюджет погрешностей."""
    use = [f for f in flights if f.g > 0 and f.g_err > 0]
    if not use:
        return None
    g_i = np.array([f.g for f in use])
    w = 1.0 / np.array([f.g_err for f in use]) ** 2
    g = float(np.sum(w * g_i) / np.sum(w))
    stat = float(1.0 / np.sqrt(np.sum(w)))
    if len(use) >= 2:
        # Если участки расходятся сильнее, чем обещают их ошибки, честнее взять
        # разброс между участками (ошибка среднего по их стандартному отклонению).
        scatter = float(np.std(g_i, ddof=1) / np.sqrt(len(use)))
        if scatter > stat:
            notes.append(f"g по участкам расходятся сильнее ошибок подгонки: "
                         f"берём разброс {scatter:.3f} вместо {stat:.3f} м/с²")
            stat = scatter
    scale = g * scale_rel_unc            # g ∝ масштаб (метры/пиксель)
    time = 2 * g * fps_rel_unc           # g ∝ 1/T², значит δg/g = 2·δfps/fps
    total = float(np.sqrt(stat ** 2 + scale ** 2 + time ** 2))
    return GResult(g, stat, scale, time, total, len(use))


def _bounces(full_flights: list[Flight | None], h0: float | None) -> BounceResult:
    # Сохраняем пропуски при расчёте e, чтобы сравнивать соседние отскоки.
    heights = [h0, *(f.height_m if f else None for f in full_flights)]
    e_h = [float(np.sqrt(next_h / h)) for h, next_h in zip(heights, heights[1:])
           if h is not None and h > 0 and next_h is not None]
    durs = [f.duration_s if f else None for f in full_flights]
    e_t = [next_t / t for t, next_t in zip(durs, durs[1:]) if t and next_t]

    def mean_err(v):
        if not v:
            return None, None
        return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) >= 2 else None)

    eh, eh_err = mean_err(e_h)
    et, et_err = mean_err(e_t)
    return BounceResult([h for h in heights if h is not None], e_h, e_t, eh, eh_err, et, et_err)


# ---------------------------------------------------------------- отчёт / CLI

def report(r: PhysicsResult) -> str:
    L = [f"частота кадров: {r.fps:.1f} fps"]
    L.append("участки полёта:")
    for f in r.flights:
        extra = ""
        if f.complete:
            extra = f"  h = {f.height_m*100:.1f} см"
            if f.duration_s is not None:
                extra += f", T = {f.duration_s:.3f} с"
        L.append(f"  {f.kind:8s} {f.t0:6.3f}–{f.t1:6.3f} с  n={f.n:3d}  "
                 f"g = {f.g:6.3f} ± {f.g_err:.3f}  (СКО {f.rms_mm:.1f} мм){extra}")
    if r.g:
        G = r.g
        L.append(f"g = {G.g:.3f} ± {G.total:.3f} м/с²  "
                 f"({G.total / G.g * 100:.1f} %; отклонение от 9.81: "
                 f"{(G.g - 9.81) / 9.81 * 100:+.1f} %)")
        L.append(f"  бюджет Δg: статистика {G.stat:.3f}, масштаб {G.scale:.3f}, "
                 f"время {G.time:.3f}  (участков: {G.n_flights})")
    B = r.bounces
    if B.heights_m:
        L.append("высоты (над уровнем касания), см: " +
                 ", ".join(f"{h*100:.1f}" for h in B.heights_m))
    if B.e_height is not None:
        err = f" ± {B.e_height_err:.3f}" if B.e_height_err else ""
        L.append(f"e по высотам  = {B.e_height:.3f}{err}   "
                 f"[{', '.join(f'{e:.3f}' for e in B.e_by_height)}]")
    if B.e_time is not None:
        err = f" ± {B.e_time_err:.3f}" if B.e_time_err else ""
        L.append(f"e по времени  = {B.e_time:.3f}{err}   "
                 f"[{', '.join(f'{e:.3f}' for e in B.e_by_time)}]")
    for n in r.notes:
        L.append(f"  [!] {n}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="Физика по треку в метрах: g ± Δg, e")
    ap.add_argument("track_m_csv")
    ap.add_argument("--scale-unc", type=float, default=None,
                    help="относительная погрешность масштаба (0.015 = 1.5 %%); "
                         "по умолчанию — из calib.json рядом с треком")
    ap.add_argument("--fps-unc", type=float, default=0.0,
                    help="относительная погрешность частоты кадров (по умолчанию 0)")
    ap.add_argument("--fall-start", type=float,
                    help="время первого кадра свободного полёта в треке, с")
    ap.add_argument("--first-contact", type=float,
                    help="время первого касания пола в треке, с")
    args = ap.parse_args()

    folder = os.path.dirname(args.track_m_csv)
    scale_unc = args.scale_unc
    calib_path = os.path.join(folder, "calib.json")
    if scale_unc is None:
        if os.path.exists(calib_path):
            with open(calib_path) as fh:
                calib = json.load(fh)
            scale_unc = calib["rel_uncertainty"]
            print(f"калибровка: {calib['mode']}, δмасштаб = {scale_unc*100:.1f} % "
                  f"(из {calib_path})")
            # Предупреждения калибровки повторяем здесь: если масштаб сомнителен,
            # итоговое g тоже, даже когда параболы легли идеально.
            for n in calib.get("notes", []):
                print(f"  [!] калибровка: {n}")
        else:
            ap.error("нет calib.json рядом с треком — перезапусти src.calibrate "
                     "или задай --scale-unc")

    try:
        r = analyze(pd.read_csv(args.track_m_csv), scale_unc, args.fps_unc,
                    fall_start_s=args.fall_start, first_contact_s=args.first_contact)
    except ValueError as exc:
        ap.error(str(exc))
    print(report(r))
    out = os.path.join(folder, "physics.json")
    with open(out, "w") as fh:
        json.dump(asdict(r), fh, ensure_ascii=False, indent=2)
    print(f"  сохранено: {out}")


if __name__ == "__main__":
    main()
