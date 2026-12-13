"""Compare ArUco side and measured inter-marker gaps on the Pixel 7 board.

Run from the repository root: uv run python docs/shooting/calibration_board_2026_11_26.py
Uses the frame at 1 s of playback; does not alter or copy the original videos.
"""
from pathlib import Path
import subprocess
import cv2
import numpy as np

ROOT = Path('data/videos/26,11,26')
FILES = {'30': 'PXL_20261126_174651453.mp4', '60': 'PXL_20261126_174910016.mp4',
         '120': 'PXL_20261126_175256576.mp4', '240': 'PXL_20261126_175141867.mp4'}
# Measured edge-to-edge distances, not distances between marker centres.
GAPS_MM = ((0, 1, 160.0), (1, 2, 157.6))
ASSUMED_MARKER_MM = 89.95  # only one marker was measured; its id is unknown

def right_corners(points):
    """Top and bottom right in image coordinates (not encoded ArUco order)."""
    right = points[np.argsort(points[:, 0])[-2:]]
    return right[np.argsort(right[:, 1])]

def main():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    print('fps,разрешение,id0 мм/px,id1 мм/px,id2 мм/px,зазор01 мм/px,зазор12 мм/px')
    for fps, filename in FILES.items():
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', '1', '-i', str(ROOT / filename),
                              '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', '-'],
                             check=True, stdout=subprocess.PIPE).stdout
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        corners, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        if ids is None:
            raise RuntimeError(f'{filename}: маркеры не найдены')
        points = {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.flatten())}
        if set(points) != {0, 1, 2}:
            raise RuntimeError(f'{filename}: найдены ID {sorted(points)}, нужны 0, 1, 2')
        scales = []
        for i in (0, 1, 2):
            p = points[i]
            lengths = [np.linalg.norm(p[k] - p[(k + 1) % 4]) for k in range(4)]
            scales.append(ASSUMED_MARKER_MM / np.mean(lengths))
        for lower, upper, distance in GAPS_MM:
            upper_right_of_lower = right_corners(points[lower])[0]
            lower_right_of_upper = right_corners(points[upper])[1]
            scales.append(distance / np.linalg.norm(upper_right_of_lower - lower_right_of_upper))
        print(f'{fps},{image.shape[1]}x{image.shape[0]},' + ','.join(f'{s:.6f}' for s in scales))

if __name__ == '__main__':
    main()
