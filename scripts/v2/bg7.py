import numpy as np, cv2
from geom import *
M = cv2.imread('../master_1920x1080.jpg').astype(np.float32)
H,W=M.shape[:2]
uh,vh=grid_local(HOUR_ANG)
um,vm=grid_local(MIN_ANG)
ys,xs=np.mgrid[0:H,0:W]
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
hub=rad<19.5
# expanded hand region including interiors and shadows
hour=sd_round_rect(uh,vh,21.0,6.0,100.0,11.0)<=0
minute=sd_round_rect(um,vm,20.5,6.0,80.5,10.5)<=0
mask=(hour|minute)&(~hub)
mask=cv2.dilate(mask.astype(np.uint8), np.ones((3,3),np.uint8))>0
mask[hub]=False

poly=np.load('../glass_poly.npy').astype(np.int32)
dial=np.zeros((H,W),np.uint8); cv2.fillPoly(dial,[poly],1)
dial_er=cv2.erode(dial, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
valid=(dial_er>0)&(~mask)&(rad>22)
src=cv2.bilateralFilter(M, 9, 18, 4)
out=M.copy()
R=36
for y,x in zip(*np.nonzero(mask)):
    y0,y1=max(0,y-R),min(H,y+R+1)
    x0,x1=max(0,x-R),min(W,x+R+1)
    yy,xx=np.mgrid[y0:y1,x0:x1]
    v=valid[y0:y1,x0:x1]
    dx=xx-x; dy=yy-y
    ds=(dx+dy).astype(np.float32); dt=(dx-dy).astype(np.float32)
    w=np.exp(-(ds**2)/(2*1.8**2))*np.exp(-(dt**2)/(2*22**2))*np.exp(-(dx*dx+dy*dy)/(2*28**2))
    w=w*v
    if w.sum()<1e-3:
        continue
    out[y,x]=(src[y0:y1,x0:x1]*w[:,:,None]).sum((0,1))/w.sum()
cv2.imwrite('bg_full2.png', np.clip(out,0,255).astype(np.uint8))
cv2.imwrite('mask_full2.png', mask.astype(np.uint8)*255)
cv2.imwrite('z_bg_full2.png', cv2.resize(np.clip(out[420:630,890:1050],0,255).astype(np.uint8),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
print('mask', mask.sum())
