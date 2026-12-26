import numpy as np,cv2
from common import *
M,B0=load()
V2=cv2.imread('../v2/background_plate.png').astype(np.float32)
H,W=M.shape[:2]
hr=np.load('hour_ring.npy'); mr=np.load('minute_ring.npy')
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
# stroke mask: rings dilated a bit, but exclude interiors
stroke=(hr|mr)
stroke=cv2.dilate(stroke.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
# interiors: body minus ring
hb=np.load('hour_body.npy'); mb=np.load('minute_body.npy')
interior=(hb & ~hr) | (mb & ~mr)
# shrink interior so stroke edges included
interior=cv2.erode(interior.astype(np.uint8), np.ones((3,3),np.uint8))>0
mask=stroke & (~interior) & (rad>19)
# also include residual ghosts from v2: where v2 differs from master? 
low=cv2.GaussianBlur(V2,(0,0),2.0)
fill=harmonic(low, mask, None)
np.save('stroke_mask.npy',mask)
cv2.imwrite('bg_keep_low.png',np.clip(fill,0,255).astype(np.uint8))
cv2.imwrite('z_bg_keep.png',cv2.resize(np.clip(fill[420:630,890:1050],0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))
vis=M.copy(); vis[mask]=[0,0,255]
cv2.imwrite('z_stroke_mask.png',cv2.resize(vis[420:630,890:1050].astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST))
print(mask.sum())
