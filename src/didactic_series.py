"""Расчёты по сериям измерений из общих отчётов v1."""
from dataclasses import dataclass
from math import hypot, isfinite, sqrt
from statistics import mean, stdev


@dataclass(frozen=True)
class Line:
    slope: float
    intercept: float
    residuals: tuple[float, ...]
    slope_uncertainty: float | None


def line_fit(x, y, ux, uy):
    """МНК со свободным членом и консервативной оценкой чувствительности наклона."""
    mx, my = mean(x), mean(y)
    dx = [value - mx for value in x]
    dy = [value - my for value in y]
    spread = sum(value**2 for value in dx)
    if not spread:
        return None
    slope = sum(a * b for a, b in zip(dx, dy)) / spread
    intercept = my - slope * mx
    residuals = tuple(b - slope * a for a, b in zip(dx, dy))
    uncertainty = None
    if all(value is not None for value in (*ux, *uy)):
        scatter = sqrt(sum(value**2 for value in residuals) / ((len(x) - 2) * spread))
        # Общие весы, линейка и FPS могут коррелировать значения из разных строк.
        sensitivity = sum((abs(b - 2 * slope * a) * sx + abs(a) * sy) / spread
                          for a, b, sx, sy in zip(dx, dy, ux, uy))
        uncertainty = max(scatter, sensitivity)
    return Line(slope, intercept, residuals, uncertainty)


def loss_budget(drop, bounce, extra, basis):
    """Доля 1−h/H и верхняя оценка вклада неизвестной ковариации пары высот."""
    H, h = drop["value"], bounce["value"]
    components = []
    for q in (drop, bounce):
        entries = q.get("uncertainty_components", {})
        if not {"tracking", "contact_selection", "contact_deformation", "ruler_length",
                "ruler_clicks"}.issubset(entries):
            break
        # Один множитель масштаба у двух высот из одного трека сокращается.
        included = [value for key, value in entries.items() if key not in {"ruler_length", "ruler_clicks"}]
        if any(value is None or not isfinite(value) or value < 0 for value in included):
            break
        components.append(hypot(*included))
    if len(components) != 2 or extra is None or not basis:
        return 1 - h / H, None
    u_drop, u_bounce = (hypot(value, extra) for value in components)
    return 1 - h / H, u_bounce / H + (h / H) * u_drop / H


def series_estimate(values, uncertainties):
    """Общая шкала в записи вкладов может сохраниться между повторами."""
    center = mean(values)
    if any(value is None for value in uncertainties):
        return center, None
    repeat = stdev(values) / sqrt(len(values)) if len(values) > 1 else 0
    return center, hypot(repeat, max(uncertainties))


def period_series(observations):
    """Не складывать повторяемость и ошибку подгонки одного шума дважды."""
    values = [q["value"] for _, q in observations]
    center = mean(values)
    random_fits, shared_fps, extra = [], [], []
    for record, q in observations:
        facts = record["facts"]
        terms = q.get("uncertainty_components", {})
        if (q.get("standard_uncertainty") is None or terms.get("fit") is None or terms.get("fps") is None
                or facts.get("extra_uncertainty") is None or not facts.get("uncertainty_basis")):
            return center, None
        random_fits.append(terms["fit"])
        shared_fps.append(terms["fps"])
        extra.append(facts["extra_uncertainty"])
    n = len(values)
    repeat = stdev(values) / sqrt(n) if n > 1 else 0
    fit = hypot(*random_fits) / n
    return center, hypot(max(fit, repeat), max(shared_fps), max(extra))
