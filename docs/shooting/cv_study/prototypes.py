"""Изолированные детекторы для эксперимента. Кадры подаются с нуля по порядку."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, hypot, pi, sqrt
from numbers import Integral

import cv2
import numpy as np

from src.detector import Detection, Detector
from src.detector_color import ColorDetector


@dataclass(frozen=True)
class Seed:
    frame: int
    x: float
    y: float
    radius: float


def build_prototypes(color: ColorDetector, seed: Seed | None = None) -> dict[str, Detector]:
    """Новые экземпляры на каждый клип. ROI и масштаб площади общие с HSV."""
    detectors = {"hybrid": HybridDetector(color)}
    if seed is not None:
        detectors["template_seeded"] = TemplateDetector(seed)
        detectors["flow_seeded"] = FlowDetector(seed)
    return detectors


class HybridDetector(Detector):
    """Допускает более тусклый цвет, проверяет форму и межкадровую связь."""

    def __init__(self, color: ColorDetector):
        self.color = color
        self.lower = color.lo.copy()
        self.lower[1:] = np.maximum(20, self.lower[1:].astype(float) * .75).astype(np.uint8)
        self.previous_value = None
        self.gap = 0

    def detect(self, frame, prev=None):
        height, width = frame.shape[:2]
        roi = self.color.roi or (0, 0, 1, 1)
        left, top, right, bottom = (int(roi[0] * width), int(roi[1] * height),
                                     int(roi[2] * width), int(roi[3] * height))
        if right <= left or bottom <= top:
            return None
        hsv = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2HSV)
        value = hsv[:, :, 2].copy()
        difference = None if self.previous_value is None else cv2.absdiff(value, self.previous_value)
        self.previous_value = value
        mask = cv2.inRange(hsv, self.lower, self.color.hi)
        # Закрываем только небольшие разрывы (например, светлый шов).
        default_radius = sqrt(self.color.min_area / pi)
        radius = prev.radius if prev is not None else default_radius
        close_size = min(13, max(3, 2 * round(.10 * radius) + 1))
        closing = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, closing)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.color.kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if not self.color.min_area < area < self.color.max_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if x == 0 or y == 0 or x + w >= right - left or y + h >= bottom - top:
                continue
            aspect = min(w, h) / max(w, h)
            perimeter = cv2.arcLength(contour, True)
            circularity = min(1., 4 * pi * area / perimeter**2)
            if aspect < .42 or circularity < .48:
                continue
            moments = cv2.moments(contour)
            cx, cy = moments["m10"] / area + left, moments["m01"] / area + top
            observed_radius = sqrt(area / pi)
            motion = 0.
            if difference is not None:
                inside = np.zeros((h, w), np.uint8)
                local_contour = contour - np.array([x, y], np.int32)
                cv2.drawContours(inside, [local_contour], 0, 255, cv2.FILLED)
                motion = np.mean(difference[y:y + h, x:x + w][inside > 0] > 14)
            score = .50 * circularity + .20 * aspect + .30 * motion
            if prev is not None:
                distance = hypot(cx - prev.cx, cy - prev.cy) / radius
                max_distance = min(10., 4.5 + 1.5 * self.gap)
                size_ratio = observed_radius / radius
                if distance > max_distance or not .42 <= size_ratio <= 2.3:
                    continue
                proximity = 1 - distance / max_distance
                size_match = min(size_ratio, 1 / size_ratio)
                score = .45 * score + .35 * proximity + .20 * size_match
            candidates.append((score, Detection(cx, cy, observed_radius, float(score))))
        candidates.sort(key=lambda candidate: candidate[0], reverse=True)
        if not candidates or (len(candidates) > 1 and candidates[0][0] - candidates[1][0] < .045):
            self.gap += 1
            return None
        self.gap = 0
        return candidates[0][1]


def _radial_edges(gray, x, y, expected):
    """Расстояния до сильнейшего края на каждом луче около ожидаемого контура."""
    height, width = gray.shape
    extent = 1.4 * expected + 1
    if not (extent < x < width - extent and extent < y < height - extent):
        return None
    angles = np.linspace(0, 2 * pi, 40, endpoint=False)
    radii = np.linspace(.62 * expected, 1.38 * expected, max(11, ceil(.76 * expected)))
    xs = x + np.cos(angles)[:, None] * radii[None, :]
    ys = y + np.sin(angles)[:, None] * radii[None, :]
    samples = cv2.remap(gray, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
    samples = samples.astype(np.float32)
    # Берём максимум градиента на каждом луче, затем проверяем согласие лучей.
    gradient = (samples[:, 2:] - samples[:, :-2]) / (radii[2] - radii[0])
    strongest = np.argmax(np.abs(gradient), axis=1)
    edge_radius = radii[1:-1][strongest]
    edge_strength = gradient[np.arange(len(angles)), strongest]
    return angles, edge_radius, np.abs(edge_strength) >= 3.


def _observed_radius(gray, x, y, expected):
    """Радиус по измеримому радиальному градиенту, подтверждённому по окружности."""
    edges = _radial_edges(gray, x, y, expected)
    if edges is None:
        return None
    _, edge_radius, good = edges
    if np.count_nonzero(good) < 28:
        return None
    radius = float(np.median(edge_radius[good]))
    agreeing = good & (np.abs(edge_radius - radius) <= max(1.5, .15 * expected))
    if np.count_nonzero(agreeing) < 28 or min(np.count_nonzero(group) for group in np.split(agreeing, 4)) < 5:
        return None
    return float(np.median(edge_radius[agreeing]))


def _fit_circle_center(points):
    # |p - center|² = r². Решаем линейное уравнение для 2*center.
    squared_distance = np.sum(points**2, axis=1)
    basis = np.column_stack((points, np.ones(len(points))))
    solution, _, rank, _ = np.linalg.lstsq(basis, squared_distance, rcond=None)
    return solution[:2] / 2 if rank == 3 else None


def _observed_anchor(gray, seed):
    """Один клик задаёт область, центр уточняется по границе на том же кадре."""
    x, y, expected = seed.x, seed.y, seed.radius
    edges = _radial_edges(gray, x, y, expected)
    if edges is None:
        return None
    angles, edge_radius, good = edges
    if np.count_nonzero(good) < 28:
        return None
    points = edge_radius[good, None] * np.column_stack((np.cos(angles[good]), np.sin(angles[good])))
    offset = _fit_circle_center(points)
    if offset is not None:
        distances = np.linalg.norm(points - offset, axis=1)
        inliers = np.abs(distances - np.median(distances)) <= max(1.5, .15 * expected)
        if np.count_nonzero(inliers) >= 28:
            offset = _fit_circle_center(points[inliers])
        if offset is not None and np.linalg.norm(offset) <= .25 * expected:
            center_x = x + float(offset[0])
            center_y = y + float(offset[1])
            radius = _observed_radius(gray, center_x, center_y, expected)
            if radius is not None:
                return center_x, center_y, radius
    radius = _observed_radius(gray, x, y, expected)
    return (x, y, radius) if radius is not None else None


class SeededDetector(Detector):
    """Якорь задаёт начальную геометрию, пропуски остаются пропусками."""

    def __init__(self, seed: Seed):
        if not isinstance(seed.frame, Integral) or seed.frame < 0:
            raise ValueError("Номер кадра якоря должен быть целым неотрицательным.")
        if not np.all(np.isfinite([seed.x, seed.y, seed.radius])) or seed.radius < 4:
            raise ValueError("Якорь требует конечных координат и радиуса от 4 пикселей.")
        self.seed = seed
        self.frame_index = -1
        self.previous_gray = None
        self.last = None
        self.last_index = None
        self.velocity = (0., 0.)

    def detect(self, frame, prev=None):
        self.frame_index += 1
        if self.frame_index < self.seed.frame:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.frame_index == self.seed.frame:
            anchor = _observed_anchor(gray, self.seed)
            if anchor is None or not self.initialize(gray, *anchor):
                return None
            x, y, radius = anchor
            confidence = 1.
        else:
            if self.last is None:
                return None
            gap = self.frame_index - self.last_index
            candidate = self.locate(gray, gap)
            if candidate is None:
                return None
            x, y, confidence = candidate
            radius = _observed_radius(gray, x, y, self.last.radius)
            if radius is None:
                return None
            self.velocity = ((x - self.last.cx) / gap, (y - self.last.cy) / gap)
        self.last = Detection(x, y, radius, confidence)
        self.last_index = self.frame_index
        self.previous_gray = gray
        return self.last


def _subpixel(values):
    left, middle, right = values
    curvature = left - 2 * middle + right
    if curvature >= -1.e-6:
        return 0.
    return float(np.clip(.5 * (left - right) / curvature, -.5, .5))


class TemplateDetector(SeededDetector):
    """Фиксированный серый шаблон с нормированной корреляцией в круге."""

    def initialize(self, gray, x, y, radius):
        self.half = ceil(1.18 * radius)
        cx, cy = round(x), round(y)
        h = self.half
        self.template = gray[cy - h:cy + h + 1, cx - h:cx + h + 1].copy()
        yy, xx = np.ogrid[-h:h + 1, -h:h + 1]
        self.mask = (((xx + cx - x)**2 + (yy + cy - y)**2) <= (1.13 * radius)**2).astype(np.uint8)
        self.seed_offset = (x - cx, y - cy)
        return self.template.shape == self.mask.shape and np.std(self.template[self.mask > 0]) >= 4

    def locate(self, gray, gap):
        if gap > 8:
            return None
        h, w = gray.shape
        x, y, radius = self.last.cx, self.last.cy, self.last.radius
        search = ceil(self.half + min(8., 4.5 + (gap - 1) * 1.2) * radius)
        left, right = max(0, round(x) - search), min(w, round(x) + search + 1)
        top, bottom = max(0, round(y) - search), min(h, round(y) + search + 1)
        if min(right - left, bottom - top) < 2 * self.half + 1:
            return None
        scores = cv2.matchTemplate(gray[top:bottom, left:right], self.template,
                                   cv2.TM_CCOEFF_NORMED, mask=self.mask)
        scores[~np.isfinite(scores)] = -1.
        _, best, _, (ix, iy) = cv2.minMaxLoc(scores)
        if best < .57:
            return None
        # Второй независимый максимум нужен для отказа при двух похожих мячах.
        alternatives = scores.copy()
        exclusion = ceil(1.5 * radius)
        cv2.circle(alternatives, (ix, iy), exclusion, -1., cv2.FILLED)
        if best - float(alternatives.max()) < .06:
            return None
        dx = _subpixel(scores[iy, ix - 1:ix + 2]) if 0 < ix < scores.shape[1] - 1 else 0.
        dy = _subpixel(scores[iy - 1:iy + 2, ix]) if 0 < iy < scores.shape[0] - 1 else 0.
        center_x = left + ix + self.half + dx + self.seed_offset[0]
        center_y = top + iy + self.half + dy + self.seed_offset[1]
        if hypot(center_x - x, center_y - y) > search - self.half:
            return None
        return center_x, center_y, float(min(1., best))


class FlowDetector(SeededDetector):
    """Сопровождение собственных признаков мяча с обратной проверкой LK."""

    def initialize(self, gray, x, y, radius):
        return True

    def locate(self, gray, gap):
        if gap > 3:
            return None
        x, y, r = self.last.cx, self.last.cy, self.last.radius
        h, w = gray.shape
        max_step = min(8., 4.5 + (gap - 1) * 1.2) * r
        padding = ceil(max_step + 2.5 * r)
        left, right = max(0, round(x) - padding), min(w, round(x) + padding + 1)
        top, bottom = max(0, round(y) - padding), min(h, round(y) + padding + 1)
        previous = self.previous_gray[top:bottom, left:right]
        current = gray[top:bottom, left:right]
        feature_mask = np.zeros_like(previous)
        cv2.circle(feature_mask, (round(x) - left, round(y) - top), round(.96 * r), 255, cv2.FILLED)
        points = cv2.goodFeaturesToTrack(previous, maxCorners=32, qualityLevel=.015,
                                         minDistance=max(2., .20 * r), mask=feature_mask)
        if points is None or len(points) < 4:
            return None
        win = min(61, max(11, 2 * round(.42 * r) + 1))
        settings = {"winSize": (win, win), "maxLevel": 3,
                    "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, .02),
                    "flags": cv2.OPTFLOW_USE_INITIAL_FLOW}
        prediction = points + np.array(self.velocity, np.float32) * gap
        forward, moved, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, prediction, **settings)
        good_forward = (moved.ravel() > 0) & np.isfinite(forward).all(axis=(1, 2))
        if np.count_nonzero(good_forward) < 4:
            return None
        forward = forward[good_forward]
        origin = points[good_forward]
        backward, matched, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, origin.copy(), **settings)
        consistent = ((matched.ravel() > 0)
                      & (np.linalg.norm((backward - origin)[:, 0], axis=1) <= max(1., .07 * r)))
        if np.count_nonzero(consistent) < 4:
            return None
        displacement = (forward - origin)[consistent, 0]
        center_motion = np.median(displacement, axis=0)
        agreement = np.linalg.norm(displacement - center_motion, axis=1) <= max(1.3, .10 * r)
        support = origin[consistent, 0][agreement]
        if len(support) < max(4, ceil(.45 * len(points))) or np.min(np.ptp(support, axis=0)) < .55 * r:
            return None
        dx, dy = np.median(displacement[agreement], axis=0)
        if hypot(dx, dy) > max_step:
            return None
        return float(x + dx), float(y + dy), len(support) / len(points)
