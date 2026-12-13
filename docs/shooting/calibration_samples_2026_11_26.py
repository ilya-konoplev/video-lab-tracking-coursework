import csv,subprocess,cv2,numpy as np
from pathlib import Path
base=Path('data/videos/26,11,26')
rows=list(csv.DictReader(open(base/'intervals.csv')))
ids=['30-01','30-06','60-01','60-09','120-04','120-06','240-01','240-05']
det=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
print('id,time,found,scale_marker_mm_px,gap01_mm_px,gap12_mm_px')
for target in ids:
 r=next(x for x in rows if x['id']==target); ts=(float(r['начало_воспроизведения_с'])+float(r['конец_воспроизведения_с']))/2
 try:
  raw=subprocess.run(['ffmpeg','-v','error','-ss',str(ts),'-i',str(base/r['исходник']),'-frames:v','1','-f','image2pipe','-vcodec','png','-'],check=True,stdout=subprocess.PIPE).stdout
  image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR);cs,ids2,_=det.detectMarkers(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY));p={int(i):c.reshape(4,2) for c,i in zip(cs,ids2.flatten())} if ids2 is not None else {}
  if len(p)!=3: print(target,ts,sorted(p),sep=',');continue
  sides=[np.mean([np.linalg.norm(q[k]-q[(k+1)%4]) for k in range(4)]) for q in p.values()]
  def right(k):
   pts=p[k]; v=pts[np.argsort(pts[:,0])[-2:]];return v[np.argsort(v[:,1])]
  print(f'{target},{ts:.3f},3,{89.95/np.median(sides):.6f},{160/np.linalg.norm(right(0)[0]-right(1)[1]):.6f},{157.6/np.linalg.norm(right(1)[0]-right(2)[1]):.6f}')
 except Exception as e: print(target,ts,'ERROR',str(e),sep=',')
