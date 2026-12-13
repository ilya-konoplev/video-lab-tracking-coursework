"""Полуавтоматический анализ падения по подтверждённой пользователем цели."""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from numbers import Integral, Real

import pandas as pd

from src.detector import Detector
from src.detector_color import ColorDetector
from src.fall_video import analyze_track
from src.motion import color, read_tracks
from src.tracking import COLUMNS

EVENTS = {
    "release": ("fall_events", "release_s"),
    "first_contact": ("fall_events", "first_contact_s"),
    "apex": ("first_bounce", "apex_s"),
    "second_contact": ("first_bounce", "second_contact_s"),
}


@dataclass(frozen=True)
class Target:
    frame: int
    x_px: float
    y_px: float

    def __post_init__(self):
        if not _is_frame(self.frame):
            raise ValueError("Номер кадра цели должен быть неотрицательным целым числом.")
        if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or v < 0
               for v in (self.x_px, self.y_px)):
            raise ValueError("Укажите конечные координаты центра цели в пикселях.")


def _is_frame(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


class AnchoredColor(Detector):
    """Сопоставить контур по якорю и непрерывности. Потеря завершает трек."""

    def __init__(self, base: ColorDetector, target: Target):
        self.base = base
        self.target = target
        self.frame = -1
        self.anchor_radius = None
        self.last = None
        self.step = 0.0
        self.velocity = (0.0, 0.0)
        self.other_contours = []
        self.failure = None

    def stop(self, code, reason):
        self.failure = {"frame": self.frame, "reason_code": code, "reason": reason}
        return None

    def detect(self, frame, prev=None):
        self.frame += 1
        if self.failure is not None or self.frame < self.target.frame:
            return None
        candidates = self.base.candidates(frame)
        if self.frame == self.target.frame:
            x, y = self.target.x_px, self.target.y_px
            height, width = frame.shape[:2]
            if not (x < width and y < height):
                return self.stop("anchor_outside", "Отметка цели находится за границей кадра.")
            matches = [c for c in candidates if hypot(x - c.cx, y - c.cy) <= .8 * c.radius]
            if len(matches) != 1:
                return self.stop("anchor_unconfirmed",
                                 "В указанной точке нет однозначного контура цели. "
                                 "Выберите кадр с различимым мячом и отметьте его центр.")
            self.last, = matches
            self.anchor_radius = self.last.radius
            self.other_contours = [c for c in candidates if c is not self.last]
            return self.last

        last = self.last
        # До следующего кадра мяч может резко изменить направление на ударе.
        # Используем размер и шаг, оставаясь консервативными при двух кандидатах.
        radius = self.anchor_radius
        reach = min(7 * radius, max(.8 * radius, 2.5 * self.step + .5 * radius))
        local = [c for c in candidates if hypot(c.cx - last.cx, c.cy - last.cy) <= reach]
        if len(local) > 1:
            return self.stop("identity_ambiguous",
                             "Рядом с целью несколько похожих контуров. Уточните область поиска.")
        if not local or not .72 <= local[0].radius / radius <= 1.32:
            return self.stop("identity_lost",
                             "Непрерывное наблюдение цели прервалось. Проверьте перекрытие и границы области поиска.")
        current, = local
        vx, vy = self.velocity
        lateral_error = abs(current.cx - last.cx - vx)
        if lateral_error > max(2., .5 * radius, 2 * abs(vx)):
            return self.stop("identity_lost",
                             "Контур резко сместился вбок. Проверьте, остался ли в кадре отмеченный мяч.")
        if not .76 <= current.radius / last.radius <= 1.28:
            return self.stop("identity_lost", "Контур цели резко изменился. Связать соседние кадры не удалось.")
        predicted_error = hypot(current.cx - last.cx - vx, current.cy - last.cy - vy)
        for other in self.other_contours:
            other_distance = hypot(current.cx - other.cx, current.cy - other.cy)
            if other_distance < .8 * radius and other_distance + .15 * radius < predicted_error:
                return self.stop("identity_ambiguous", "Единственный видимый контур совпал с прежним посторонним объектом.")
        self.velocity = (current.cx - last.cx, current.cy - last.cy)
        self.step = hypot(*self.velocity)
        self.other_contours = [c for c in candidates if c is not current]
        self.last = current
        return current


def _window_inputs(windows):
    if windows is None:
        return {}
    if not isinstance(windows, dict):
        raise ValueError("Окна событий задаются парами номеров кадров.")
    inputs = {}
    for name, pair in windows.items():
        if name not in EVENTS:
            raise ValueError(f"Неизвестное событие {name!r}.")
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                not all(_is_frame(item) for item in pair) or pair[0] >= pair[1]):
            raise ValueError("Для события укажите два различных возрастающих номера кадров.")
        inputs[name] = {"frames": [int(item) for item in pair], "source": "user_frame_selection"}
    return inputs


def _review_windows(track, diagnostics, requested):
    """Подтвердить только наблюдаемые скобки, согласованные с отбором событий."""
    results = {}
    for name, mark in requested.items():
        left, right = mark["frames"]
        reviewed = {**mark, "status": "unverified"}
        results[name] = reviewed
        observed = track.loc[track.frame.between(left - 1, right + 1)]
        group, time_key = EVENTS[name]
        event = diagnostics.get(group, {})
        timed = event.get("status") == "ok" or event.get("reason_code") == "missing_scale"
        estimate = event.get(time_key) if timed else None
        if right - left > 2:
            reviewed["reason"] = "Окно шире двух кадров. Сохранено как заметка."
        elif len(observed) != right - left + 3 or observed.y_px.isna().any():
            reviewed["reason"] = "В окне события или рядом с ним отсутствуют наблюдаемые координаты."
        elif estimate is None:
            reviewed["reason"] = "Физический анализ не подтвердил это событие."
        else:
            lo, hi = observed.t.iloc[1], observed.t.iloc[-2]
            if lo <= estimate <= hi:
                reviewed.update(status="consistent", time_bracket_s=[float(lo), float(hi)])
            else:
                reviewed["reason"] = "Окно не содержит время, подтверждённое физическим анализом."
    return results


def _record_review(summary, track, target, roi, inputs, identity):
    diagnostics = summary["diagnostics"]
    events = _review_windows(track, diagnostics, inputs)
    anchor = None if target is None else {
        "frame": int(target.frame), "x_px": float(target.x_px), "y_px": float(target.y_px),
    }
    review = {"target": anchor, "roi": list(map(float, roi)) if roi is not None else None,
              "target_source": "user_center_on_frame" if target else None,
              "roi_source": "user_search_region" if roi is not None else "detector_default",
              "identity": identity, "events": events}
    release = events.get("release", {}).get("time_bracket_s")
    contact = events.get("first_contact", {}).get("time_bracket_s")
    if release and contact and release[1] < contact[0]:
        review["fall_duration_bracket_s"] = [contact[0] - release[1], contact[1] - release[0]]
    diagnostics["review"] = review
    return track, summary


def analyze_assisted(video, *, model="fall", target=None, roi=None, event_windows=None,
                     ruler=None, fps=None, fps_rel_unc=None, ball_config=None):
    """Применить штатную физику к HSV-треку с явным подтверждением цели."""
    if model not in ("fall", "bounce"):
        raise ValueError(f"Неизвестный анализ полётов {model!r}.")
    inputs = _window_inputs(event_windows)
    detector = color(ball_config)
    if roi is not None:
        if (not isinstance(roi, (tuple, list)) or len(roi) != 4 or
                any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in roi) or
                not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)):
            raise ValueError("Укажите непустую область поиска внутри кадра.")
        detector.roi = tuple(roi)
    if target is None:
        track = pd.DataFrame(columns=COLUMNS)
        reason = "Отметьте центр различимого исследуемого объекта на кадре."
        summary = {"status": "needs_measurement", "reason": reason, "quantities": {},
                   "diagnostics": {}, "warnings": []}
        return _record_review(summary, track, target, roi, inputs,
                              {"status": "unconfirmed", "reason_code": "anchor_required", "reason": reason})
    if not isinstance(target, Target):
        raise ValueError("Укажите кадр и координаты центра цели.")
    guarded = AnchoredColor(detector, target)
    tracks, summary = read_tracks(video, {"ball": guarded}, fps=fps)
    track = tracks["ball"]
    summary["fps_rel_unc"] = fps_rel_unc
    identity = {"status": "anchored_continuous", "anchor_frame": int(target.frame)}
    failure = guarded.failure
    if guarded.last is None and failure is None:
        failure = {"frame": int(target.frame), "reason_code": "anchor_frame_missing",
                   "reason": "Выбранный кадр якоря отсутствует в записи."}
    if failure:
        identity = {"status": "unconfirmed", **failure}
        summary.update(status="unusable", reason=failure["reason"])
    if summary["status"] == "ok":
        track, summary = analyze_track(track, summary, model=model, ruler=ruler,
                                       fps_rel_unc=fps_rel_unc, events_only=True)
    return _record_review(summary, track, target, roi, inputs, identity)
