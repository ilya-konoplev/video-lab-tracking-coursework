"""Проверка границ извлечения при неравномерных временных метках."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from src.run_interval import extract_interval


class IntervalTest(unittest.TestCase):
    def test_last_frame_before_end_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'source.mkv'
            fragment = Path(temp) / 'fragment.mkv'
            subprocess.run([
                'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                'testsrc=size=64x64:rate=10:duration=1', '-vf',
                "setpts=PTS+if(eq(N\\,0)\\,0\\,0.04/TB)",
                '-c:v', 'ffv1', '-fps_mode', 'passthrough', '-enc_time_base',
                'filter', str(source),
            ], check=True)
            extract_interval(source, 0.05, 0.45, fragment)
            probe = subprocess.check_output([
                'ffprobe', '-v', 'error', '-count_frames', '-select_streams',
                'v:0', '-show_entries', 'stream=nb_read_frames', '-of', 'json',
                str(fragment),
            ], text=True)
            # PTS источника: 0.00, 0.14, 0.24, 0.34, 0.44, ...
            # Четыре кадра в полуинтервале [0.05, 0.45).
            self.assertEqual(int(json.loads(probe)['streams'][0]['nb_read_frames']), 4)

    def test_full_range_pixels_survive_extraction(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'full.mkv'
            fragment = Path(temp) / 'fragment.mkv'
            subprocess.run([
                'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                'testsrc=size=64x64:rate=10:duration=1', '-vf', 'format=yuv420p',
                '-c:v', 'ffv1', '-color_range', 'pc', str(source),
            ], check=True)
            extract_interval(source, 0, 0.5, fragment)

            def hashes(path, duration=None):
                command = ['ffmpeg', '-v', 'error', '-i', str(path)]
                if duration is not None:
                    command += ['-t', str(duration)]
                command += ['-fps_mode', 'passthrough', '-enc_time_base',
                            'filter', '-f', 'framemd5', '-']
                lines = subprocess.check_output(command, text=True).splitlines()
                return [line.split(',')[-1].strip() for line in lines
                        if not line.startswith('#')]

            self.assertEqual(hashes(source, 0.5), hashes(fragment))


if __name__ == '__main__':
    unittest.main()
