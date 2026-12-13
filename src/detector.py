"""Интерфейс Детектора — общий контракт для всех реализаций.

Любой детектор (сейчас `color`, в фазе D — `yolo`) принимает кадр и возвращает
одну находку `Detection` или `None` (мяч не найден). Благодаря общему интерфейсу
детекторы взаимозаменяемы, а остальной пайплайн (трекинг, калибровка, физика)
не знает, какой именно детектор работает.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Detection:
    """Находка в одном кадре (в пикселях)."""
    cx: float          # центр X (субпиксельно, по моментам)
    cy: float          # центр Y
    radius: float      # радиус, px
    confidence: float  # уверенность 0..1


class Detector:
    """Базовый интерфейс. Реализации переопределяют detect()."""

    def detect(self, frame, prev: Detection | None = None) -> Detection | None:
        """Кадр -> Detection или None.

        prev — находка на предыдущем кадре (подсказка). Если кандидатов
        несколько, детектор выбирает ближайший к prev (устойчивость трека).
        """
        raise NotImplementedError
