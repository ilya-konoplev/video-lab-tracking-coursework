"""Независимые испытания подтверждения цели и ручных скобок в MP4."""
from math import floor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from src.assisted_fall import Target, analyze_assisted
from src.experiments import analyze_experiment
from tests.rebound_reference import FLOOR_CENTER_PX, HEIGHT, PIXELS_PER_METER, RULER, ReboundReference


class IndependentAssistedIdentityTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.video = Path(directory.name) / "independent-target.mp4"
        self.ref = ReboundReference(next_restitution=0)
        self.target = Target(frame=5, x_px=119.25, y_px=FLOOR_CENTER_PX - HEIGHT * PIXELS_PER_METER)

    def verify_refusal(self, result, *codes):
        track, summary = result
        self.assertIn(summary["status"], ("unusable", "needs_measurement"), summary)
        self.assertNotIn("fall_duration_s", summary["quantities"])
        self.assertNotIn("first_bounce_height_m", summary["quantities"])
        identity = summary["diagnostics"]["review"]["identity"]
        self.assertEqual(identity["status"], "unconfirmed", identity)
        self.assertIn(identity["reason_code"], codes)
        return track, summary

    def test_only_distractor_at_other_location_needs_target_confirmation(self):
        self.ref.write_video(self.video, hide_target=True, distractor_offset_px=65)
        _, automatic = analyze_experiment(self.video, "fall")
        self.assertEqual(automatic["status"], "ok", automatic)
        self.assertIn("fall_duration_s", automatic["quantities"])
        guided = analyze_assisted(self.video, target=self.target)
        self.verify_refusal(guided, "anchor_unconfirmed")
        self.verify_refusal(analyze_assisted(self.video), "anchor_required")

    def test_clear_target_with_separate_distractor_and_search_region(self):
        self.ref.write_video(self.video, distractor_offset_px=65)
        roi = [.3, .04, .66, .96]
        track, summary = analyze_assisted(self.video, target=self.target, roi=roi)
        self.assertEqual(summary["status"], "ok", summary)
        self.assertAlmostEqual(summary["quantities"]["fall_duration_s"]["value"],
                               self.ref.fall_time, delta=1 / self.ref.fps)
        self.assertLess(float((track.x_px.dropna() - self.target.x_px).abs().max()), 2.)
        review = summary["diagnostics"]["review"]
        self.assertEqual(review["identity"]["status"], "anchored_continuous")
        self.assertEqual(review["roi"], roi)
        self.assertEqual(review["roi_source"], "user_search_region")
        self.assertEqual(review["target_source"], "user_center_on_frame")

    def test_target_returns_after_loss_but_analysis_does_not_reacquire(self):
        self.ref.write_video(self.video, distractor_offset_px=65,
                             missing=((self.ref.first_contact, .035),))
        track, summary = self.verify_refusal(analyze_assisted(self.video, target=self.target), "identity_lost")
        loss = summary["diagnostics"]["review"]["identity"]["frame"]
        self.assertTrue(track.loc[track.frame.ge(loss), "y_px"].isna().all())
        self.assertTrue(track.loc[track.frame.lt(loss), "y_px"].notna().any())

    def test_distractor_approaching_target_makes_association_ambiguous(self):
        self.ref.write_video(self.video, distractor_offset_px=65, approach_at_s=self.ref.first_contact)
        self.verify_refusal(analyze_assisted(self.video, target=self.target),
                            "identity_ambiguous", "identity_lost")

    def test_distractor_cannot_replace_target_by_a_lateral_jump(self):
        # Одинаковая вертикаль движения недостаточна для HSV-сопоставления:
        # следующий круг появился на 17 px правее, цель до этого неподвижна.
        switch = .17
        self.ref.write_video(self.video, distractor_offset_px=17, distractor_start_s=switch,
                             target_stop_s=switch)
        self.verify_refusal(analyze_assisted(self.video, target=self.target), "identity_lost")

    def test_lateral_swap_is_rejected_even_during_fast_descent(self):
        switch = self.ref.release + .24
        self.ref.write_video(self.video, distractor_offset_px=27, distractor_start_s=switch,
                             target_stop_s=switch)
        _, summary = self.verify_refusal(analyze_assisted(self.video, target=self.target), "identity_lost")
        loss = summary["diagnostics"]["review"]["identity"]["frame"]
        self.assertAlmostEqual(loss / self.ref.fps, switch, delta=1 / self.ref.fps)

    def test_reviewed_window_records_provenance_and_preserves_automatic_estimate(self):
        self.ref.write_video(self.video)
        _, original = analyze_assisted(self.video, target=self.target, model="bounce", ruler=RULER)
        first = floor(self.ref.first_contact * self.ref.fps)
        early = first - 12
        _, checked = analyze_assisted(self.video, target=self.target, model="bounce", ruler=RULER,
                                      event_windows={"first_contact": (first - 1, first + 1),
                                                     "apex": (early, early + 1)})
        self.assertEqual(checked["status"], "ok", checked)
        events = checked["diagnostics"]["review"]["events"]
        self.assertEqual(events["first_contact"]["status"], "consistent", events)
        self.assertEqual(events["first_contact"]["source"], "user_frame_selection")
        lo, hi = events["first_contact"]["time_bracket_s"]
        self.assertLessEqual(lo, self.ref.first_contact)
        self.assertGreaterEqual(hi, self.ref.first_contact)
        self.assertEqual(events["apex"]["status"], "unverified")
        self.assertEqual(checked["quantities"], original["quantities"])

    def test_visible_apex_time_can_be_checked_before_measuring_scale(self):
        self.ref.write_video(self.video)
        apex = floor(self.ref.apex * self.ref.fps)
        _, summary = analyze_assisted(self.video, target=self.target, model="bounce",
                                      event_windows={"apex": (apex, apex + 1)})
        event = summary["diagnostics"]["first_bounce"]
        self.assertEqual(event["status"], "needs_measurement")
        self.assertAlmostEqual(event["apex_s"], self.ref.apex, delta=1 / self.ref.fps)
        self.assertNotIn("first_bounce_height_m", summary["quantities"])
        self.assertEqual(summary["diagnostics"]["review"]["events"]["apex"]["status"], "consistent")

    def test_hidden_apex_window_remains_an_unverified_request(self):
        self.ref.write_video(self.video, missing=((self.ref.apex, .023),))
        apex = floor(self.ref.apex * self.ref.fps)
        _, summary = self.verify_refusal(analyze_assisted(
            self.video, target=self.target, model="bounce", ruler=RULER,
            event_windows={"apex": (apex, apex + 1)},
        ), "identity_lost")
        mark = summary["diagnostics"]["review"]["events"]["apex"]
        self.assertEqual(mark["status"], "unverified")
        self.assertEqual(mark["frames"], [apex, apex + 1])
        self.assertNotIn("time_bracket_s", mark)
