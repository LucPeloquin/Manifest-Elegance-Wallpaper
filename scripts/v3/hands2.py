import numpy as np,cv2
from common import *
M,B0=load()
B=cv2.imread('bgh_e6.png').astype(np.float32)
hr=np.load('hour_ring.npy'); mr=np.load('minute_ring.npy')
H,W=hr.shape
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)

Dl=np.linalg.norm(M-B,axis=2)
Dl_s=cv2.GaussianBlur(Dl,(0,0),0.6)

# alpha: difference relative to local hand contrast
# estimate scale: use high percentile of diff in ring
print('hour diff pct', np.percentile(Dl_s[hr],[50,75,90,98]))
print('min diff pct', np.percentile(Dl_s[mr],[50,75,90,98]))

def make_alpha(ring, scale):
    a=np.clip(Dl_s/scale,0,1)
    a[~ring]=0
    a[Dl_s<8]=0
    # smooth
    a=cv2.GaussianBlur(a,(0,0),0.5)
    a[~cv2.dilate(ring.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)]=0
    return a

ha=make_alpha(hr, 55)
ma=make_alpha(mr, 55)

# ownership: minute owns overlap if minute ring, except where hour ring and not minute
# For overlap, decide by which hand's stroke. We'll handle later.
over=hr&mr
print('overlap',over.sum())

def showa(a,fn,color):
    vis=M.copy()
    vis=vis*(1-0.65*a[:,:,None])+np.array(color)*(0.65*a[:,:,None])
    cv2.imwrite(fn,cv2.resize(np.clip(vis[420:630,890:1050],0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST))
showa(ha,'ha1.png',[0,0,255])
showa(ma,'ma1.png',[0,255,0])
np.save('ha1.npy',ha); np.save('ma1.npy',ma)
