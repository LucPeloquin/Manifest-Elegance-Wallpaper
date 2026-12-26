import cv2, numpy as np
def edges(fr, y0, y1, thr):
    g=fr[y0:y1,700:1220].astype(np.float32).max(2)
    col=g.max(0)
    xs=np.where(col>thr)[0]
    if len(xs)==0: return None
    return 700+int(xs[0]), 700+int(xs[-1]), 700+float((np.clip(col-thr,0,None)*np.arange(len(col))).sum()/np.clip(col-thr,0,None).sum())
for thr in [30,50,80]:
  print('thr', thr)
  for i in [0,40,46,78,80,156]:
    fr=cv2.imread(f'seq/f{i:03d}.png')
    print(i,'top',edges(fr,0,18,thr),'bot',edges(fr,1060,1080,thr))
