"""Pixel 7 board check. Run from project root; times are playback seconds.

Line positions are intensity-profile estimates in fixed, manually selected image
strips, not independent manual markings or uncertainties. Outputs CSV to stdout.
"""
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path('data/videos/26,11,26')
FILES = {'30': 'PXL_20261126_174651453.mp4', '60': 'PXL_20261126_174910016.mp4',
         '120': 'PXL_20261126_175256576.mp4', '240': 'PXL_20261126_175141867.mp4'}
SAMPLES = {'30': [1, 11.75, 62.5], '60': [1, 11, 85.25],
           '120': [1, 118, 164], '240': [1, 52, 316]}
# Physical width and height refer to the board axes, not encoded marker orientation.
SIZES = {0: (91.1, 89.8), 1: (89.7, 90.3), 2: (90.5, 89.8)}
# (x start, x end, estimated y) for top and bottom strokes. The lower slow-motion
# stroke is weak and near the ruler edge, so the estimate must be treated cautiously.
STRIPS = {'30': [(710, 750, 1929), (700, 745, 2767)],
          '60': [(710, 750, 1925), (700, 745, 2765)],
          '120': [(375, 397, 962), (395, 401, 1311)],
          '240': [(375, 397, 962), (395, 401, 1311)]}


def frame(filename, time):
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-ss', str(time), '-i',
        str(ROOT / filename), '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', '-'])
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'No frame: {filename} at {time}')
    return image


def ordered(p):
    # Camera is approximately upright and board edges approximately horizontal/vertical.
    q = p[np.argsort(p[:, 1])]
    top = q[:2][np.argsort(q[:2, 0])]
    bottom = q[2:][np.argsort(q[2:, 0])]
    return np.array([top[0], top[1], bottom[1], bottom[0]])


def line_y(gray, strip):
    x1, x2, y = strip
    # A linear background compensates gradual illumination across the 13-pixel band.
    ys = np.arange(y - 6, y + 7)
    profile = gray[ys, x1:x2].mean(axis=1)
    background = np.linspace(profile[:2].mean(), profile[-2:].mean(), len(ys))
    contrast = background - profile
    k = int(np.argmax(contrast[2:-2])) + 2
    # A non-dark or boundary peak is not evidence of a visible stroke.
    if contrast[k] <= 0 or k in (2, len(ys) - 3):
        return float('nan'), float(contrast[k])
    # Parabolic interpolation around the darkest contrast sample.
    a, b, c = contrast[k-1:k+2]
    d = a - 2*b + c
    offset = 0 if abs(d) < 1e-9 else np.clip(0.5*(a-c)/d, -0.5, 0.5)
    return float(ys[k] + offset), float(contrast[k])


def main():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    writer = csv.writer(sys.stdout)
    writer.writerow(['fps', 'playback_s', 'top_y', 'bottom_y', 'top_contrast', 'bottom_contrast',
        'ruler_mm_px', 'id0_vertical', 'id1_vertical', 'id2_vertical',
        'id0_horizontal', 'id1_horizontal', 'id2_horizontal', 'gap01_mm_px', 'gap12_mm_px',
        'gap01_ruler_mm', 'gap12_ruler_mm'])
    for fps, times in SAMPLES.items():
        for time in times:
            img = frame(FILES[fps], time)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = detector.detectMarkers(gray)
            markers = {int(i): ordered(c.reshape(4, 2)) for c, i in zip(corners, ids.flatten())} if ids is not None else {}
            if not all(i in markers for i in SIZES):
                print(f'Missing marker: {fps} {time} {list(markers)}', file=sys.stderr)
                continue
            top, tc = line_y(gray, STRIPS[fps][0]); bottom, bc = line_y(gray, STRIPS[fps][1])
            ruler = 500 / (bottom - top)
            vertical, horizontal = [], []
            for i, (width, height) in SIZES.items():
                tl, tr, br, bl = markers[i]
                vertical.append(height / np.mean([np.linalg.norm(bl-tl), np.linalg.norm(br-tr)]))
                horizontal.append(width / np.mean([np.linalg.norm(tr-tl), np.linalg.norm(br-bl)]))
            gap_px = [np.linalg.norm(markers[0][1] - markers[1][2]),
                      np.linalg.norm(markers[1][1] - markers[2][2])]
            values = [fps, time, top, bottom, tc, bc, ruler, *vertical, *horizontal,
                      160/gap_px[0], 157.6/gap_px[1], ruler*gap_px[0], ruler*gap_px[1]]
            writer.writerow([f'{v:.4f}' if isinstance(v, (float, np.floating)) else v for v in values])


if __name__ == '__main__':
    main()
