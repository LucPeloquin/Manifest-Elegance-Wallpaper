import numpy as np,cv2
from common import *
M,B=load()
H,W=M.shape[:2]
low=cv2.GaussianBlur(M,(0,0),2.5)
hp=M-low
name='d4'
mask=np.load(f'mask_{name}.npy')
fill=cv2.imread(f'bgh_{name}_low.png').astype(np.float32)
# dial interior approx box
dial=np.zeros((H,W),bool); dial[424:552,878:1030]=True; dial[552:616,912:1004]=True
valid=(~mask)&dial
res=[]
for dy in range(-80,81,1):
  for dx in range(-80,81,1):
    sy0,sy1=max(0,-dy),min(H,H-dy); sx0,sx1=max(0,-dx),min(W,W-dx)
    m=mask[sy0:sy1,sx0:sx1]
    if m.sum()<mask.sum(): continue
    v=valid[sy0+dy:sy1+dy, sx0+dx:sx1+dx]
    bad=(m & ~v).sum()
    res.append((bad,abs(dy)+abs(dx),dy,dx))
res.sort()
print(res[:15])
