import numpy as np, cv2
from geom import *
M = cv2.imread('../master_1920x1080.jpg').astype(np.float32)
mask = cv2.imread('mask_full2.png',0)>0
H,W=M.shape[:2]
ys,xs=np.mgrid[0:H,0:W]
poly=np.load('../glass_poly.npy').astype(np.int32)
dial=np.zeros((H,W),np.uint8); cv2.fillPoly(dial,[poly],1)
dial_er=cv2.erode(dial, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
valid=(dial_er>0)&(~mask)&(rad>22)
src=cv2.bilateralFilter(M, 9, 18, 4)

def fill(sig_s, sig_t, sig_r):
    out=M.copy()
    R=40
    for y,x in zip(*np.nonzero(mask)):
        y0,y1=max(0,y-R),min(H,y+R+1)
        x0,x1=max(0,x-R),min(W,x+R+1)
        yy,xx=np.mgrid[y0:y1,x0:x1]
        v=valid[y0:y1,x0:x1]
        dx=(xx-x).astype(np.float32); dy=(yy-y).astype(np.float32)
        ds=dx+dy; dt=dx-dy
        w=np.exp(-(ds**2)/(2*sig_s**2))*np.exp(-(dt**2)/(2*sig_t**2))*np.exp(-(dx*dx+dy*dy)/(2*sig_r**2))
        w=w*v
        if w.sum()<1e-3:
            continue
        out[y,x]=(src[y0:y1,x0:x1]*w[:,:,None]).sum((0,1))/w.sum()
    return out

for sig_s,sig_t,sig_r,name in [(1.4,10,24,'a'),(2.2,14,26,'b'),(1.2,8,20,'c')]:
    out=fill(sig_s,sig_t,sig_r)
    cv2.imwrite(f'bg_tune_{name}.png', np.clip(out,0,255).astype(np.uint8))
    cv2.imwrite(f'z_tune_{name}.png', cv2.resize(np.clip(out[420:630,890:1050],0,255).astype(np.uint8),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
    print(name,'done')
