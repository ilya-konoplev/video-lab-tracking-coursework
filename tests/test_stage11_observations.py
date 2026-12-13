"""Сквозные эталоны этапа 11. Координаты и события задаёт генератор видео."""

from math import cos, exp, pi, radians, sin, sqrt, tan
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import cv2
import numpy as np

from src.experiments import analyze_experiment
from tests.didactic_reference import BALL_COLOR, PIVOT_COLOR, _encode


FPS = 40
RELEASE_S = .50
RELEASE = {"release_s": RELEASE_S, "release_unc_s": .5 / FPS}


def render(centers, size, *, missing=(), ruler=None, small_dark=False):
    width, height = size
    background = 210 if small_dark else 47
    radius = 3.6 if small_dark else 10
    colors = ((15, 15, 15),) if small_dark else (BALL_COLOR, PIVOT_COLOR)

    def frames():
        for index, row in enumerate(centers):
            image = np.full((height, width, 3), background, dtype=np.uint8)
            if ruler:
                start, finish = [tuple(np.rint(point).astype(int)) for point in ruler["points_px"]]
                cv2.line(image, start, finish, (145, 145, 145), 1, cv2.LINE_AA)
                for tick in (start, finish):
                    cv2.circle(image, tick, 3, (195, 195, 195), 1, cv2.LINE_AA)
            for color, center in zip(colors, row):
                if index not in missing:
                    pixel = tuple(np.rint(16 * np.asarray(center)).astype(int))
                    cv2.circle(image, pixel, round(radius * 16), color, -1, cv2.LINE_AA, shift=4)
            yield image

    return _encode(frames(), fps=FPS, size=size)


def motion_clip(model, *, kind="cubic", direction=1, missing=(), remaining=.18, index=0,
                acceleration=None):
    """Все скорости и расстояния заданы в СИ, затем проецируются на кадр."""
    horizontal = model == "incline"
    distance, duration = (.50, 1.) if horizontal else (.40, 2.)
    scale = 410.
    size = (440, 410)
    count = round(FPS * (RELEASE_S + duration + remaining))
    angle = radians(20)
    axis = np.array((cos(angle), sin(angle))) if horizontal else np.array((0, -1))
    origin = np.array((54., 104.)) if horizontal else np.array((190., 319. if direction > 0 else 90.))
    origin[0] += index
    ruler_start = np.array((47., 155.)) if horizontal else np.array((65., 352.))
    ruler_end = ruler_start + .6 * scale * axis
    ruler = {"points_px": [ruler_start.tolist(), ruler_end.tolist()], "length_m": .6,
             "length_unc_m": .0005, "click_unc_px": .5}
    times = np.maximum(0, np.arange(count) / FPS - RELEASE_S)
    fraction = times / duration
    if kind == "cubic":
        positions = distance * (.65 * fraction**2 + .35 * fraction**3)
    elif kind == "accelerated":
        positions = .5 * acceleration * times**2
    elif kind == "pushed":
        positions = distance * fraction
    else:
        raise ValueError(kind)
    coords = origin + (direction * scale * positions)[:, None] * axis
    options = {"ruler": ruler, "fps_rel_unc": .0005}
    if horizontal:
        options.update(angle_deg=20., angle_unc_deg=.2)
    else:
        options.update(mass1_kg=.500, mass2_kg=.520)
    return render(coords[:, None, :], size, missing=missing, ruler=ruler), options


def coupled_clip(*, maximum_s=10., remaining=5., index=0):
    """Полупериод мод 15 с, затухающая огибающая достигает максимума раньше."""
    delta = pi / 30
    damping = delta / tan(delta * maximum_s)
    carrier = 2 * pi * 1.25
    centers = []
    length_px = 300
    for frame in range(round(FPS * (RELEASE_S + maximum_s + remaining))):
        t = max(0., frame / FPS - RELEASE_S)
        wave = exp(-damping * t)
        # Поправка sin удерживает скорость первого маятника равной нулю при отпускании.
        x1 = 85 * wave * cos(delta * t) * (cos(carrier * t) + damping / carrier * sin(carrier * t))
        x2 = 85 * wave * sin(delta * t) * sin(carrier * t)
        centers.append(((125 + x1 + index, 25 + sqrt(length_px**2 - x1*x1)),
                        (350 + x2 + index, 25 + sqrt(length_px**2 - x2*x2))))
    return render(centers, (500, 370))


def collision_clip(*, mass1=.17, mass2=.22, incoming=.70, second_before=0., restitution=.73,
                   offset_px=0., axis_sign=1, delayed_window=False):
    """Удар с независимо вычисленной скоростью второго шара из импульса и e."""
    scale, contact = 320., .58
    times = np.arange(58 if delayed_window else 49) / FPS - contact
    velocity2 = (mass1 * incoming + mass2 * second_before
                 + mass1 * restitution * (incoming - second_before)) / (mass1 + mass2)
    velocity1 = velocity2 - restitution * (incoming - second_before)
    x1 = 224 + scale * np.where(times < 0, incoming, velocity1) * times
    x2 = 244 + scale * np.where(times < 0, second_before, velocity2) * times
    if delayed_window:
        transient = (times >= 0) & (times < .35)
        # Изменяет скорость сразу после удара на −0,30 м/с. Поздний участок
        # совпадает с прежней прямой, поэтому одной проверки её продолжения мало.
        t = times[transient]
        x2[transient] -= scale * .30 * t * (1 - t / .35)**2
    marker1 = np.column_stack((x1, np.full_like(times, 122)))
    marker2 = np.column_stack((x2, np.full_like(times, 122 + offset_px)))
    ruler = {"points_px": [[20, 170], [340, 170]][::axis_sign], "length_m": 1.,
             "length_unc_m": .001, "click_unc_px": .5}
    options = {"ruler": ruler, "before_s": [.16, .55], "after_s": [.61, 1.01],
               "mass1_kg": mass1, "mass2_kg": mass2, "fps_rel_unc": .0005}
    if delayed_window:
        options.update(before_s=[.14, .47], after_s=[.95, 1.37])
    return render(np.stack((marker1, marker2), axis=1), (460, 210), ruler=ruler), options, velocity2


def stokes_clip(*, speed=.008, diameter=.0022, width=.15, accelerating=False, index=0, small_dark=False):
    scale = 3200. if small_dark else 10000.
    times = np.arange(85) / FPS
    distance = speed * times**2 if accelerating else speed * times
    if accelerating:
        distance /= times[-1]
    marker = np.column_stack((np.full_like(times, 174 + index), 35 + scale * distance))
    ruler = {"points_px": [[70, 30], [70, round(30 + .020 * scale)]], "length_m": .020,
             "length_unc_m": .00005, "click_unc_px": .5}
    options = {"ruler": ruler, "diameter_m": diameter, "vessel_width_m": width,
               "sphere_density_kg_m3": 2490., "fluid_density_kg_m3": 1260., "fps_rel_unc": .0005}
    size = (800, 760) if small_dark else (340, 260)
    return render(marker[:, None, :], size, ruler=ruler, small_dark=small_dark), options


class Stage11ObservationTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "trial.mp4"

    def analyze(self, model, video, **options):
        self.path.write_bytes(video)
        return analyze_experiment(self.path, model, **options)[1]

    def observed(self, report, key):
        self.assertIn(key, report["quantities"], report["diagnostics"])
        return report["quantities"][key]["value"]

    def test_coupled_observed_peak_is_earlier_than_half_beat(self):
        report = self.analyze("coupled", coupled_clip(), observation=RELEASE)
        event = self.observed(report, "envelope_peak_time_s")
        # Острые вершины несущей с |x| раз в 0,4 с и погрешность оценки огибающей.
        self.assertAlmostEqual(event, 10., delta=.55)
        self.assertGreater(abs(event - 15.), 4.)
        self.assertEqual(report["diagnostics"]["target_observation"]["status"], "ok")

    def test_coupled_clip_without_falling_envelope_has_no_peak(self):
        report = self.analyze("coupled", coupled_clip(remaining=-1.5), observation=RELEASE)
        self.assertNotIn("envelope_peak_time_s", report["quantities"])
        self.assertNotEqual(report["diagnostics"]["target_observation"]["status"], "ok")

    def test_timing_crossing_of_nonquadratic_track(self):
        for model, target in (("incline", 1.), ("atwood", 2.)):
            with self.subTest(model=model):
                video, options = motion_clip(model)
                report = self.analyze(model, video, **options, observation=RELEASE)
                # 1 кадр + 1 пикс. / (410 пикс./м × 0,47 м/с) на медленном пересечении.
                self.assertAlmostEqual(self.observed(report, "time_to_distance_s"), target, delta=.035)

    def test_cropped_or_hidden_crossing_does_not_publish_time(self):
        for model, target in (("incline", 1.), ("atwood", 2.)):
            crossing_frame = round(FPS * (RELEASE_S + target))
            cases = ({"remaining": -.12}, {"missing": range(crossing_frame-2, crossing_frame+3)})
            for case in cases:
                with self.subTest(model=model, case=case):
                    video, options = motion_clip(model, **case)
                    report = self.analyze(model, video, **options, observation=RELEASE)
                    self.assertNotIn("time_to_distance_s", report["quantities"])
                    self.assertNotEqual(report["diagnostics"]["target_observation"]["status"], "ok")

    def test_atwood_downward_path_does_not_count_as_rise(self):
        video, options = motion_clip("atwood", direction=-1)
        report = self.analyze("atwood", video, **options, observation=RELEASE)
        self.assertNotIn("time_to_distance_s", report["quantities"])
        self.assertNotEqual(report["diagnostics"]["target_observation"]["status"], "ok")

    def test_obvious_impulse_at_release_is_not_start_from_rest(self):
        for model in ("incline", "atwood"):
            with self.subTest(model=model):
                video, options = motion_clip(model, kind="pushed")
                report = self.analyze(model, video, **options, observation=RELEASE)
                self.assertNotIn("time_to_distance_s", report["quantities"])
                self.assertNotEqual(report["diagnostics"]["target_observation"]["status"], "ok")

    def test_collision_reports_both_axes_and_stokes_has_independent_speed(self):
        for sign in (-1, 1):
            with self.subTest(axis_sign=sign):
                video, options, velocity2 = collision_clip(axis_sign=sign)
                report = self.analyze("collision", video, **options)
                self.assertEqual(report["status"], "ok", report["reason"])
                # 1 пикс. / (320 пикс./м × 0,38 с) для линейной оценки скорости.
                self.assertAlmostEqual(self.observed(report, "velocity2_after_m_s"), sign * velocity2, delta=.010)
                self.assertAlmostEqual(self.observed(report, "velocity2_before_m_s"), 0., delta=.010)
                self.assertAlmostEqual(self.observed(report, "restitution"), .73, delta=.025)
        for width, expected_status in ((.15, "ok"), (.09, "unusable")):
            with self.subTest(width=width):
                video, options = stokes_clip(width=width)
                report = self.analyze("stokes", video, **options)
                self.assertEqual(report["status"], expected_status, report["reason"])
                speed = self.observed(report, "terminal_speed_m_s")
                self.assertAlmostEqual(speed, .008, delta=.0001)
                if width == .15:
                    expected_re = 18 * 1260 * .008**2 / (1230 * 9.81 * .0022)
                    self.assertAlmostEqual(self.observed(report, "reynolds"), expected_re, delta=.002)
                else:
                    self.assertNotIn("viscosity_pa_s", report["quantities"])
        video, options = stokes_clip(accelerating=True)
        self.assertNotIn("terminal_speed_m_s", self.analyze("stokes", video, **options)["quantities"])
