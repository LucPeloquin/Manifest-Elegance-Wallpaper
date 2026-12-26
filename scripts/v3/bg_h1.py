import numpy as np,cv2
from common import *
M,B=load()
chg=np.load('chg.npy')
H,W=chg.shape
ys,xs=np.mgrid[0:H,0:W]
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
for dil,name in [(0,'d0'),(2,'d2'),(4,'d4')]:
    mask=chg.copy()
    if dil: mask=cv2.dilate(mask.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(dil*2+1,dil*2+1)))>0
    mask &= rad>19.0
    low=cv2.GaussianBlur(M,(0,0),2.5)
    fill=harmonic(low,mask,None)
    # grain
    hp=M-low
    # grain source: use hp where not mask; fill hp by copying? 
    out=fill.copy()
    cv2.imwrite(f'bgh_{name}_low.png',np.clip(out,0,255).astype(np.uint8))
    np.save(f'mask_{name}.npy',mask)
    c=out[420:630,890:1050]
    cv2.imwrite(f'z_bgh_{name}_low.png',cv2.resize(np.clip(c,0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))
    print(name,mask.sum())
