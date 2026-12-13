"""Проверка периодов D05 по сохранённым трекам; FPS и окна заданы при обработке."""
from pathlib import Path
import json
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter
from src.pendulum import measure_period

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'data/results/spring_2026-12-09_windows'
VIDEOS = ROOT / 'data/videos/spring_2026-12-09_windows'
rows, images = [], []
fig, axes = plt.subplots(5, 1, figsize=(13, 12), constrained_layout=True)
for n, ax in zip(range(532, 537), axes):
    name = f'IMG_0{n}.MOV'
    p = RESULTS / name
    report = json.loads((p / 'result.json').read_text())
    d = pd.read_csv(p / 'spring_track.csv')
    v = d.dropna(subset=['y_bob_px'])
    t, y = v.t.to_numpy(), v.y_bob_px.to_numpy()
    mid = (t[0] + t[-1]) / 2
    t1 = measure_period(v[v.t <= mid], 'y_bob_px')['fit']['period_s']
    t2 = measure_period(v[v.t > mid], 'y_bob_px')['fit']['period_s']
    smooth = savgol_filter(y, 11, 3)
    peaks, _ = find_peaks(smooth, distance=70, prominence=30)
    peak_period = np.median(np.diff(t[peaks])) if len(peaks) > 1 else np.nan
    coef = np.polyfit(np.arange(len(peaks)), t[peaks], 1) if len(peaks) > 2 else [np.nan]
    gaps = np.diff(v.frame.to_numpy()) - 1
    fit = report['diagnostics']['fit']
    rows.append({'video':name,'frame_first':int(v.frame.iloc[0]),'frame_last':int(v.frame.iloc[-1]),
                 'n_frames':len(d),'detections':len(v), 'max_internal_gap_frames':int(max(gaps, default=0)),
                 'period_s':fit['period_s'],'first_half_s':t1,'second_half_s':t2,
                 'peak_median_s':peak_period,'peak_regression_s':coef[0], 'n_peaks':len(peaks),
                 'fit_rms_px':fit['rms'],'fit_amplitude_px':fit['amplitude'],
                 'k_model_n_m':report['quantities']['stiffness_n_m']['value']})
    ax.plot(t, y, lw=.65, label='blue marker')
    ax.plot(t[peaks], y[peaks], 'r.', markersize=3, label='maxima')
    ax.invert_yaxis()
    ax.set_ylabel(f'{name[4:8]}\ny, px')
    ax.legend(loc='upper right', fontsize=7)
    cap = cv2.VideoCapture(str(VIDEOS / name))
    for idx in np.linspace(0, len(v)-1, 4, dtype=int):
        point = v.iloc[idx]; f=int(point.frame); cap.set(cv2.CAP_PROP_POS_FRAMES,f)
        ok, img = cap.read()
        if not ok: raise RuntimeError(f'{name}: frame {f}')
        cv2.circle(img, (round(point.x_bob_px),round(point.y_bob_px)), 18, (0,0,255), 3)
        crop = img[760:1100,470:680].copy()
        cv2.putText(crop,f'{n}/{f}',(3,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
        images.append(crop)
    cap.release()
axes[-1].set_xlabel('time, s (240 fps)')
fig.suptitle('Spring oscillations: tracked blue marker')
fig.savefig(RESULTS / 'trajectories.png', dpi=150)
cv2.imwrite(str(RESULTS / 'verification.jpg'), np.vstack([np.hstack(images[i:i+4]) for i in range(0,len(images),4)]))
pd.DataFrame(rows).to_csv(RESULTS / 'period_diagnostics.csv', index=False)
print(pd.DataFrame(rows).round(5).to_string(index=False))
