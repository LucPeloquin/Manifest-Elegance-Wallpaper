import numpy as np, cv2
from geom import *
M=cv2.imread('../master_1920x1080.jpg').astype(np.float32)
H,W=M.shape[:2]
hm=np.load('hour_ring2.npy'); mm=np.load('minute_ring2.npy')
ys,xs=np.mgrid[0:H,0:W]
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
mask=((hm|mm)&(rad>=18.6))
mask=cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))>0
mask[rad<18.6]=False

# source for sampling: exclude dilated mask so shadows aren't sampled
bad=cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
src=cv2.bilateralFilter(M, 7, 14, 3)

d=np.array([1.,-1.]); d/=np.linalg.norm(d)
out=M.copy()
for y,x in zip(*np.nonzero(mask)):
    ends=[]
    for sign in (1,-1):
        found=None
        for s in np.arange(0.5, 50, 0.5):
            xx=x+sign*d[0]*s; yy=y+sign*d[1]*s
            ix,iy=int(round(xx)),int(round(yy))
            if ix<1 or iy<1 or ix>=W-1 or iy>=H-1:
                break
            if not bad[iy,ix] and rad[iy,ix]>20:
                col=cv2.getRectSubPix(src,(1,1),(float(xx),float(yy)))[0,0]
                found=(s,col)
                break
        ends.append(found)
    a,b=ends
    if a and b:
        out[y,x]=(a[1]*b[0]+b[1]*a[0])/(a[0]+b[0])
    elif a:
        out[y,x]=a[1]
    elif b:
        out[y,x]=b[1]
cv2.imwrite('bg_dir_ring.png', np.clip(out,0,255).astype(np.uint8))
cv2.imwrite('z_bg_dir_ring.png', cv2.resize(np.clip(out[420:630,890:1050],0,255).astype(np.uint8),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
print('mask', mask.sum())
