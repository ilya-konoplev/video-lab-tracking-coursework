"""Диагностика подгонки треков D08 в пикселях без метрической калибровки."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'data/results/atwood_first_240fps_windows_final'
rows = []
fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
for n, ax in zip(range(528, 532), axes.flat):
    name = f'IMG_0{n}.MOV'
    path = RESULTS / name
    report = json.loads((path / 'result.json').read_text())
    d = pd.read_csv(path / 'atwood_track.csv').dropna(subset=['x_px', 'y_px'])
    t = d.t.to_numpy() - d.t.iloc[0]
    y = d.y_px.to_numpy()
    coeff = np.polyfit(t, y, 2)
    fit = np.polyval(coeff, t)
    inner = np.polyfit(t[5:-5], y[5:-5], 2)
    rows.append({'video': name, 'frame_first': int(d.frame.iloc[0]),
                 'frame_last': int(d.frame.iloc[-1]), 'detections': len(d),
                 'max_gap_frames': report['diagnostics']['longest_gap_frames'],
                 'acceleration_y_down_px_s2': 2 * coeff[0],
                 'acceleration_trim5_px_s2': 2 * inner[0],
                 'fit_rms_px': np.sqrt(np.mean((fit - y)**2))})
    ax.plot(t, y, '.', markersize=3, label='detector')
    ax.plot(t, fit, label='quadratic fit')
    ax.invert_yaxis()
    ax.set_title(name)
    ax.set_xlabel('time from window start, s (240 fps assumed)')
    ax.set_ylabel('image y, px (upwards on plot)')
    ax.legend()
fig.suptitle('Atwood: ascending load; diagnostic, no spatial calibration')
fig.savefig(RESULTS / 'pixel_trajectories.png', dpi=150)
pd.DataFrame(rows).to_csv(RESULTS / 'pixel_fit_diagnostics.csv', index=False)
print(pd.DataFrame(rows).round(2).to_string(index=False))
