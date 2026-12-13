import cv2, numpy as np
from scipy.signal import find_peaks, lombscargle
from pathlib import Path
out = Path('data/results/spring_2026-12-09_independent')
out.mkdir(parents=True, exist_ok=True)
for path in sorted(Path('data/2026-12-09/пружинка').glob('*.MOV')):
 cap=cv2.VideoCapture(str(path)); values=[]
 while True:
  ok,img=cap.read()
  if not ok:break
  h=cv2.cvtColor(img[700:1300,440:700],cv2.COLOR_BGR2HSV)
  mask=cv2.inRange(h,np.array([95,70,40]),np.array([140,255,255])); mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
  n,lab,stat,cent=cv2.connectedComponentsWithStats(mask)
  if n<=1: values.append(np.nan); continue
  i=1+np.argmax(stat[1:,4]); values.append(cent[i,1]+700 if stat[i,4]>=6 else np.nan)
 a=np.array(values); np.save(out / (path.stem + '.npy'), a)
 print(path.name,'n',len(a),'valid',np.isfinite(a).sum(), 'range',np.nanpercentile(a,[5,50,95]))
 # Estimate period in playback seconds by Lomb-Scargle; only latter 70%, remove linear drift.
 idx=np.arange(len(a)); sel=(idx>len(a)*.30)&np.isfinite(a); x=idx[sel]/30; y=a[sel]; y=y-np.polyval(np.polyfit(x,y,1),x)
 freq=np.linspace(.08,.8,1800); p=lombscargle(x,y,2*np.pi*freq); inds,_=find_peaks(p,distance=50); inds=inds[np.argsort(p[inds])[-3:]][::-1]
 print('dominant playback periods, assuming 240fps in real s',[(round(1/freq[i],3),round(1/freq[i]/8,4)) for i in inds],flush=True)
