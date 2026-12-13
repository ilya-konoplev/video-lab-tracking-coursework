"""Independent darkness signal in left swing region, no application imports."""
import argparse, json, subprocess
from pathlib import Path
import cv2
import numpy as np
from scipy.signal import find_peaks

p = argparse.ArgumentParser()
p.add_argument('video')
p.add_argument('--output', default='darkness_period.json')
a = p.parse_args()
cmd = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'csv=p=0', a.video]
pts = np.array([float(line.split(',')[0]) for line in subprocess.check_output(cmd, text=True).splitlines() if line.strip()])
cap = cv2.VideoCapture(a.video)
regions = {'main':[365,480,1300,1360], 'narrow':[380,470,1310,1350], 'wide':[350,490,1290,1370]}
signals = {key:[] for key in regions}
while True:
    ok, frame = cap.read()
    if not ok: break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for key, (x0,x1,y0,y1) in regions.items():
        signals[key].append(float(np.mean(gray[y0:y1,x0:x1])))
cap.release()
if len(pts) != len(signals['main']): raise ValueError('Timestamp/frame count mismatch')
mask = (pts >= 5) & (pts <= 35)
results = {}
for key, signal in signals.items():
    s = np.array(signal)[mask]; t = pts[mask]
    for prominence in (1,2,3):
        peaks, _ = find_peaks(-s, distance=45, prominence=prominence)
        times = t[peaks]
        if len(times)<2: continue
        slope, intercept = np.polyfit(np.arange(len(times)), times, 1)
        results[f'{key}_prom{prominence}'] = {'count':len(times), 'peak_times_s':times.tolist(), 'period_linear_fit_s':float(slope), 'period_endpoints_s':float((times[-1]-times[0])/(len(times)-1)), 'interval_std_s':float(np.std(np.diff(times))), 'residual_rms_s':float(np.sqrt(np.mean((times-(intercept+slope*np.arange(len(times))))**2)))}
output={'method':'mean grayscale darkness in fixed left ROI; minima and linear fit of event times; event times from video PTS', 'window_s':[5,35], 'roi_x0_x1_y0_y1_pixels':regions, 'minimum_peak_distance_frames':45, 'frame_count':len(pts), 'results':results}
Path(a.output).write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(output,ensure_ascii=False,indent=2))
