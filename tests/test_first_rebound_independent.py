"""Независимая приёмка первого отскока на точных треках и кодированном видео."""
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from src.experiments import analyze_experiment
from src.flight_events import measure_events
from tests.rebound_reference import FLOOR_CENTER_PX, G, HEIGHT, PIXELS_PER_METER, RULER, ReboundReference


def analyze(reference, **options):
    events, quantities = measure_events(reference.track(**options), reference.fps, .001,
                                        measure_bounce=True, scale=1 / PIXELS_PER_METER,
                                        relative_scale={"ruler_length": 0.0, "ruler_clicks": 0.0})
    return events, quantities


class IndependentFirstReboundTest(TestCase):
    def assert_rebound(self, reference, events, quantities, *, observed_second=True):
        rebound = events["first_bounce"]
        self.assertEqual(rebound["status"], "ok", rebound)
        max_event_s = 1 / reference.fps
        self.assertAlmostEqual(events["fall_events"]["release_s"], reference.release, delta=max_event_s)
        self.assertAlmostEqual(rebound["first_contact_s"], reference.first_contact, delta=max_event_s)
        self.assertAlmostEqual(rebound["apex_s"], reference.apex, delta=max_event_s)
        if observed_second:
            self.assertIsNotNone(rebound.get("second_contact_s"), rebound)
            self.assertAlmostEqual(rebound["second_contact_s"], reference.second_contact, delta=max_event_s)
        else:
            self.assertIsNone(rebound.get("second_contact_s"), rebound)
        self.assertEqual(quantities["drop_height_m"]["unit"], "m")
        self.assertEqual(quantities["first_bounce_height_m"]["unit"], "m")
        self.assertAlmostEqual(quantities["drop_height_m"]["value"], HEIGHT,
                               delta=max(2 / PIXELS_PER_METER, .05 * HEIGHT))
        height = reference.first_rebound_height
        self.assertAlmostEqual(quantities["first_bounce_height_m"]["value"], height,
                               delta=max(2 / PIXELS_PER_METER, .05 * height))

    def test_exact_terminal_contact_does_not_depend_on_sample_phase(self):
        for fps in (60, 120, 240):
            # Малые фазы намеренно сближают предыдущую выборку с уровнем
            # пола до фактического контакта, остальные дают обычную скобку.
            for phase in (.04, .12, .55):
                with self.subTest(fps=fps, phase=phase):
                    reference = ReboundReference(fps=fps, terminal_phase=phase, next_restitution=0)
                    self.assert_rebound(reference, *analyze(reference))

    def test_no_final_rest_when_both_contacts_are_visible(self):
        reference = ReboundReference()
        end = reference.second_contact + .12
        self.assertLess(end, reference.third_contact)
        self.assert_rebound(reference, *analyze(reference, end_s=end))

    def test_partial_rebound_after_apex_retains_only_observed_events(self):
        reference = ReboundReference()
        end = reference.apex + .11
        self.assertLess(end, reference.second_contact)
        self.assert_rebound(reference, *analyze(reference, end_s=end), observed_second=False)

    def test_incomplete_rebound_before_apex_cannot_be_measured(self):
        reference = ReboundReference()
        events, quantities = analyze(reference, end_s=reference.apex - .04)
        self.assertEqual(events["fall_events"]["status"], "ok")
        self.assertEqual(events["first_bounce"]["status"], "unusable")
        self.assertNotIn("first_bounce_height_m", quantities)

    def test_missing_first_contact_or_apex_never_substitutes_a_later_rebound(self):
        reference = ReboundReference()
        for event in (reference.first_contact, reference.apex):
            with self.subTest(event=event):
                events, quantities = analyze(reference, missing=((event, .028),))
                self.assertEqual(events["first_bounce"]["status"], "unusable", events)
                self.assertNotIn("first_bounce_height_m", quantities)

    def test_hidden_second_contact_is_never_replaced_by_third_contact(self):
        reference = ReboundReference()
        events, quantities = analyze(reference, missing=((reference.second_contact, .027),))
        rebound = events["first_bounce"]
        self.assertIsNone(rebound.get("second_contact_s"), rebound)
        if "first_bounce_height_m" in quantities:
            self.assert_rebound(reference, events, quantities, observed_second=False)
        else:
            self.assertEqual(rebound["status"], "unusable")

    def test_weak_visible_rebound_with_subpixel_noise(self):
        reference = ReboundReference(restitution=.22, next_restitution=0)
        self.assert_rebound(reference, *analyze(reference, noise_px=.23))

    def test_weak_following_rebound_cannot_shift_second_contact(self):
        reference = ReboundReference(restitution=.58, next_restitution=.20)
        end = reference.third_contact - .025
        self.assert_rebound(reference, *analyze(reference, end_s=end, noise_px=.23))

    def test_ball_that_stops_without_a_rebound_does_not_get_bounce_height(self):
        reference = ReboundReference(fps=240, restitution=0, next_restitution=0)
        events, quantities = analyze(reference)
        self.assertEqual(events["fall_events"]["status"], "ok", events)
        self.assertAlmostEqual(events["fall_events"]["first_contact_s"],
                               reference.first_contact, delta=1 / reference.fps)
        self.assertEqual(events["first_bounce"]["status"], "unusable")
        self.assertNotIn("first_bounce_height_m", quantities)

    def test_later_rest_cannot_define_the_first_surface(self):
        for fps in (60, 120, 240):
            for level_change in (-.050, .025):
                with self.subTest(fps=fps, level_change=level_change):
                    ref = ReboundReference(fps=fps, next_restitution=0)
                    launch = G * (ref.apex - ref.first_contact)
                    second = ref.first_contact + (launch + sqrt(launch**2 - 2 * G * level_change)) / G
                    track = ref.track(end_s=second + .22)
                    elapsed = track.t - ref.first_contact
                    rebounding = (elapsed >= 0) & (track.t < second)
                    height = np.where(rebounding, elapsed * (launch - G * elapsed / 2), level_change)
                    track.loc[elapsed >= 0, "y_px"] = (FLOOR_CENTER_PX - PIXELS_PER_METER * height)[elapsed >= 0]
                    fall, _ = measure_events(track.copy(), fps, .001, measure_bounce=False)
                    self.assertEqual(fall["fall_events"]["contact_reference"], "trajectory_turn")
                    self.assertAlmostEqual(fall["fall_events"]["first_contact_s"], ref.first_contact, delta=1 / fps)
                    events, quantities = measure_events(track, fps, .001, measure_bounce=True,
                                                           scale=1 / PIXELS_PER_METER)
                    self.assertEqual(events["first_bounce"]["status"], "unusable")
                    self.assertNotIn("first_bounce_height_m", quantities)

    def test_mp4_before_and_after_final_rest(self):
        reference = ReboundReference(next_restitution=0)
        for end_s in (None, reference.apex + .11):
            with self.subTest(end_s=end_s), TemporaryDirectory() as directory:
                video = Path(directory) / "independent-rebound.mp4"
                reference.write_video(video, end_s=end_s)
                _, summary = analyze_experiment(video, "bounce", ruler=RULER)
                self.assert_rebound(reference, summary["diagnostics"], summary["quantities"],
                                    observed_second=end_s is None)
                acceleration = summary["quantities"].get("g_m_s2")
                if acceleration is not None:
                    self.assertEqual(acceleration["unit"], "m/s²")
                    self.assertAlmostEqual(acceleration["value"], G, delta=.25)
