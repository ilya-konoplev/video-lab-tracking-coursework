"""Полуавтоматический сценарий Streamlit с реальным синтетическим MP4."""

from hashlib import sha256
import json
from io import BytesIO
from math import floor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from streamlit.testing.v1 import AppTest

from src.assisted_ui import download_history
from tests.rebound_reference import FLOOR_CENTER_PX, HEIGHT, PIXELS_PER_METER, ReboundReference


APP = str(Path(__file__).resolve().parents[1] / "app.py")


def widget(elements, label):
    return next(element for element in elements if element.label == label)


class StreamlitAssistedTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        environment = patch.dict("os.environ", {"LAB_TRACKING_REVIEW_DIR": str(self.directory / "reports")})
        environment.start()
        self.addCleanup(environment.stop)
        self.app = AppTest.from_file(APP, default_timeout=30).run()
        self.reference = ReboundReference(next_restitution=0)

    def start(self, **video_options):
        self.app.button(key="open-assisted-analysis").click().run()
        self.assertEqual(self.app.query_params["mode"], "analysis")
        path = self.directory / "experiment.mp4"
        self.reference.write_video(path, **video_options)
        contents = path.read_bytes()
        self.app.file_uploader[0].set_value((path.name, contents, "video/mp4")).run()
        widget(self.app.selectbox, "Происхождение видео").set_value("synthetic")
        self.app.button(key="review-generate").click().run()
        self.assertFalse(self.app.exception)
        report, = list((self.directory / "reports").glob("*/automatic/result.json"))
        baseline = json.loads(report.read_bytes())
        self.assertEqual(baseline["source"], "synthetic")
        self.assertEqual(baseline["diagnostics"]["provenance"]["video_sha256"], sha256(contents).hexdigest())
        self.assertFalse(baseline["diagnostics"]["provenance"]["identity_verified"])
        self.assertTrue(widget(self.app.button, "Повторить анализ").disabled)
        return report

    def anchor(self):
        widget(self.app.checkbox, "Ввести центр цели вручную").check().run()
        widget(self.app.number_input, "X центра, px").set_value(119)
        widget(self.app.number_input, "Y центра, px").set_value(round(FLOOR_CENTER_PX - HEIGHT * PIXELS_PER_METER))
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertFalse(widget(self.app.button, "Повторить анализ").disabled)

    def repeat(self):
        widget(self.app.button, "Повторить анализ").click().run()
        self.assertFalse(self.app.exception)

    def test_preview_anchor_roi_and_revision_history(self):
        original = self.start(distractor_offset_px=65)
        original_data = original.read_bytes()
        self.anchor()
        widget(self.app.slider, "Горизонтальные границы, %").set_value((30, 66)).run()
        contact = floor(self.reference.first_contact * self.reference.fps)
        widget(self.app.text_input, "Первый контакт").set_value(f"{contact}-{contact + 1}")
        self.repeat()
        root = original.parents[1]
        reviewed, = root.glob("review-*/result.json")
        result = json.loads(reviewed.read_bytes())
        details = result["diagnostics"]["review"]
        self.assertEqual(details["roi"], [.30, 0, .66, 1])
        self.assertEqual(details["events"]["first_contact"]["status"], "consistent", details)
        self.assertEqual(result["status"], "ok")
        self.assertTrue(any("непрерывному треку" in value.value for value in self.app.success))
        self.assertTrue(self.app.get("download_button"))
        self.assertEqual(result["diagnostics"]["provenance"]["original_analysis"], "../automatic/result.json")

        widget(self.app.text_input, "Первый контакт").set_value("2-3")
        self.repeat()
        reports = list(root.glob("review-*/result.json"))
        self.assertEqual(len(reports), 2)
        statuses = {json.loads(path.read_bytes())["diagnostics"]["review"]["events"]["first_contact"]["status"]
                    for path in reports}
        self.assertEqual(statuses, {"consistent", "unverified"})
        self.assertEqual(original.read_bytes(), original_data)
        with ZipFile(BytesIO(download_history(root))) as archive:
            self.assertEqual(archive.read("automatic/result.json"), original_data)
            self.assertEqual(len(archive.namelist()), 6)
            self.assertTrue(all(path.relative_to(root).as_posix() in archive.namelist() for path in reports))

        widget(self.app.button, "Очистить отметку цели").click().run()
        self.assertFalse(self.app.exception)
        self.assertTrue(widget(self.app.button, "Повторить анализ").disabled)

    def test_only_distractor_stays_a_preview(self):
        original = self.start(hide_target=True, distractor_offset_px=65)
        baseline = json.loads(original.read_bytes())
        self.assertIn("fall_duration_s", baseline["quantities"])
        self.assertFalse(any("Время падения —" in item.value for item in self.app.markdown))
        self.anchor()
        self.repeat()
        reviewed, = original.parents[1].glob("review-*/result.json")
        result = json.loads(reviewed.read_bytes())
        self.assertEqual(result["status"], "unusable")
        self.assertFalse(result["quantities"])
        self.assertEqual(result["diagnostics"]["review"]["identity"]["reason_code"], "anchor_unconfirmed")
