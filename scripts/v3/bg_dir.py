import numpy as np,cv2
from common import *
M,B0=load()
H,W=M.shape[:2]
mask=np.load('stroke_mask.npy')
ys,xs=np.mgrid[0:H,0:W]
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
# valid source: not stroke, inside dial, not hub
poly=np.load('../glass_poly.npy').astype(np.int32)
dial=np.zeros((H,W),np.uint8); cv2.fillPoly(dial,[poly],1)
valid=(~mask)&(dial>0)&(rad>21)
src=cv2.GaussianBlur(M,(0,0),1.2)

def fill_dir(direction, maxs=80):
    d=np.array(direction,np.float32); d/=np.linalg.norm(d)
    out=M.copy()
    for y,x in zip(*np.nonzero(mask)):
        ends=[]
        for sign in (1,-1):
            found=None
            for s in np.arange(0.5,maxs,0.5):
                xx=x+sign*d[0]*s; yy=y+sign*d[1]*s
                ix,iy=int(round(xx)),int(round(yy))
                if ix<1 or iy<1 or ix>=W-1 or iy>=H-1: break
                if valid[iy,ix]:
                    col=cv2.getRectSubPix(src,(1,1),(float(xx),float(yy)))[0,0]
                    found=(s,col); break
            ends.append(found)
        a,b=ends
        if a and b:
            out[y,x]=(a[1]*b[0]+b[1]*a[0])/(a[0]+b[0])
        elif a: out[y,x]=a[1]
        elif b: out[y,x]=b[1]
    return out

for name,direc in [('diag',(-1,1)),('diag2',(-1.1,1)),('vert',(0,1)),('horiz',(1,0))]:
    out=fill_dir(direc)
    cv2.imwrite(f'bg_dir_{name}.png',np.clip(out,0,255).astype(np.uint8))
    cv2.imwrite(f'z_dir_{name}.png',cv2.resize(np.clip(out[420:630,890:1050],0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))
    print(name)
