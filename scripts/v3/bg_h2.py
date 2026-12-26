import numpy as np,cv2
from common import *
M,B=load()
chg=np.load('chg.npy')
H,W=chg.shape
ys,xs=np.mgrid[0:H,0:W]
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
low=cv2.GaussianBlur(M,(0,0),2.5)
outs=[]
for dil in [4,6,8,10]:
    mask=cv2.dilate(chg.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(dil*2+1,dil*2+1)))>0
    mask &= rad>19.0
    fill=harmonic(low,mask,None)
    np.save(f'mask_e{dil}.npy',mask)
    cv2.imwrite(f'bgh_e{dil}.png',np.clip(fill,0,255).astype(np.uint8))
    L=fill.mean(2)
    hp=L-cv2.GaussianBlur(L,(0,0),5)
    outs.append(cv2.resize(np.clip(128+hp[420:630,890:1050]*6,0,255).astype(np.uint8),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
    print(dil, mask.sum(), 'bbox', np.nonzero(mask)[1].min(), np.nonzero(mask)[1].max(), np.nonzero(mask)[0].min(), np.nonzero(mask)[0].max())
cv2.imwrite('cmp_dil.png',np.hstack(outs))
