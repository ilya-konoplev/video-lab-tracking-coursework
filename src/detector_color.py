"""Цветовой детектор мяча (HSV-сегментация). Реализация интерфейса Detector.

Шаги (полностью объяснимы на защите):
  1. BGR -> HSV (в HSV «жёлто-зелёный мяч» задаётся одним диапазоном).
  2. inRange -> бинарная маска (белое = пиксели мяча).
  3. Морфология OPEN -> убрать одиночный шум.
  4. Контуры -> кандидаты, отфильтрованные по площади.
  5. Выбор: при нескольких кандидатах — ближайший к предыдущей позиции,
     иначе крупнейший.
  6. Центр по моментам, радиус — из площади контура.

Диапазоны HSV взяты с запасом по яркости (V) — чтобы переживать плавное
изменение освещённости (ADDENDUM §5.2). Точную настройку под конкретное видео
даёт интерактивный подбор (см. hsv_tuner.py) с сохранением в JSON-конфиг.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from src.detector import Detection, Detector

# По умолчанию — яркий жёлто-зелёный теннисный мяч. H в OpenCV: 0..180.
DEFAULT_HSV_LO = (25, 70, 70)
DEFAULT_HSV_HI = (50, 255, 255)


class ColorDetector(Detector):
    def __init__(self, hsv_lo=DEFAULT_HSV_LO, hsv_hi=DEFAULT_HSV_HI,
                 min_area=30, max_area=20000, morph_ksize=5, roi=None):
        self.lo = np.array(hsv_lo, np.uint8)
        self.hi = np.array(hsv_hi, np.uint8)
        self.min_area = min_area
        self.max_area = max_area
        self.kernel = np.ones((morph_ksize, morph_ksize), np.uint8)
        if roi is not None and (len(roi) != 4 or not
                (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)):
            raise ValueError('roi: ожидаются доли кадра [x1, y1, x2, y2]')
        self.roi = roi

    @classmethod
    def from_config(cls, path: str) -> "ColorDetector":
        """Собрать детектор из JSON-конфига (вывод hsv_tuner.py)."""
        with open(path) as f:
            c = json.load(f)
        return cls(tuple(c["hsv_lo"]), tuple(c["hsv_hi"]),
                   c.get("min_area", 30), c.get("max_area", 20000),
                   c.get("morph_ksize", 5), c.get("roi"))

    def mask(self, frame):
        """Бинарная маска мяча (пригодится и для отладки, и для тюнера)."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, self.lo, self.hi)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.kernel)
        if self.roi is not None:
            h, w = m.shape
            x1, y1, x2, y2 = self.roi
            restricted = np.zeros_like(m)
            restricted[int(y1*h):int(y2*h), int(x1*w):int(x2*w)] = \
                m[int(y1*h):int(y2*h), int(x1*w):int(x2*w)]
            m = restricted
        return m

    def candidates(self, frame) -> list[Detection]:
        """Наблюдаемые контуры до применения правила выбора цели."""
        m = self.mask(frame)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        cands = []  # (cx, cy, r, area)
        for c in cnts:
            if self.roi is not None:
                # Обрезанная границей области маска даёт неверный центр и радиус.
                h, w = m.shape
                x1, y1, x2, y2 = self.roi
                left, top, right, bottom = (int(x1*w), int(y1*h),
                                             int(x2*w), int(y2*h))
                x, y, cw, ch = cv2.boundingRect(c)
                if x <= left or y <= top or x + cw >= right or y + ch >= bottom:
                    continue
            a = cv2.contourArea(c)
            if not (self.min_area < a < self.max_area):
                continue
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
            # радиус эквивалентного круга: area = pi*r^2 -> r = sqrt(area/pi).
            # Устойчивее к смазу/краю, чем minEnclosingCircle (та тянется за
            # самой дальней точкой контура и завышает размер). Радиус критичен
            # для калибровки по мячу (ball_custom), поэтому берём робастный.
            r = float(np.sqrt(a / np.pi))
            cands.append((cx, cy, r, a))

        # Доля площади пятна среди кандидатов, с которой работал детектор.
        total = sum(candidate[3] for candidate in cands)
        return [Detection(float(x), float(y), radius, float(area / total))
                for x, y, radius, area in cands]

    def detect(self, frame, prev: Detection | None = None) -> Detection | None:
        candidates = self.candidates(frame)
        if not candidates:
            return None
        if prev is None:
            return max(candidates, key=lambda candidate: candidate.confidence)
        return min(candidates, key=lambda candidate:
                   (candidate.cx - prev.cx) ** 2 + (candidate.cy - prev.cy) ** 2)
