import numpy as np,cv2
from common import *
M,B0=load()
D=cv2.imread('bg_dir_diag.png').astype(np.float32)
mask=np.load('stroke_mask.npy')
H,W=mask.shape
# smooth along direction (-1,1) inside mask, using samples along line
ang=np.rad2deg(np.arctan2(1,-1))  # direction angle
print('ang',ang)

def smooth_along(img, mask, sigma):
    # rotate so direction becomes horizontal
    # direction (-1,1) angle from x axis: atan2(1,-1)=135 deg
    rot=135.0
    R=cv2.getRotationMatrix2D((W/2,H/2), rot, 1.0)
    Ir=cv2.warpAffine(img,R,(W,H),flags=cv2.INTER_LINEAR)
    Mr=cv2.warpAffine(mask.astype(np.float32),R,(W,H),flags=cv2.INTER_LINEAR)
    # blur horizontally
    k=int(sigma*6)|1
    blur=cv2.GaussianBlur(Ir,(k,1),sigma)
    # blend only inside mask
    m=np.clip(Mr,0,1)[:,:,None]
    outr=Ir*(1-m)+blur*m
    Rinv=cv2.invertAffineTransform(R)
    out=cv2.warpAffine(outr,Rinv,(W,H),flags=cv2.INTER_LINEAR)
    # keep outside mask original
    out[~mask]=img[~mask]
    return out

for s in [2,4,7]:
    out=smooth_along(D,mask,s)
    cv2.imwrite(f'bg_dirs_{s}.png',np.clip(out,0,255).astype(np.uint8))
    cv2.imwrite(f'z_dirs_{s}.png',cv2.resize(np.clip(out[420:630,890:1050],0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))
print('done')
