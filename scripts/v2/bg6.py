import numpy as np, cv2
from geom import *
M = cv2.imread('../master_1920x1080.jpg').astype(np.float32)
mask = cv2.imread('hand_removal_mask.png',0) > 0
H,W = M.shape[:2]
ys,xs = np.mgrid[0:H,0:W]
poly=np.load('../glass_poly.npy').astype(np.int32)
dial=np.zeros((H,W),np.uint8)
cv2.fillPoly(dial,[poly],1)
dial_er=cv2.erode(dial, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
valid=(dial_er>0)&(~mask)&(rad>21)
src=cv2.bilateralFilter(M, 7, 14, 3)

out=M.copy()
R=28
for y,x in zip(*np.nonzero(mask)):
    y0,y1=max(0,y-R),min(H,y+R+1)
    x0,x1=max(0,x-R),min(W,x+R+1)
    yy,xx=np.mgrid[y0:y1,x0:x1]
    v=valid[y0:y1,x0:x1]
    if v.sum()<3:
        continue
    dx=xx-x; dy=yy-y
    ds=(dx+dy)  # s difference
    dt=(dx-dy)
    # prefer same s, allow variation along edge (dt)
    w=np.exp(-(ds**2)/(2*1.6**2)) * np.exp(-(dt**2)/(2*18**2)) * np.exp(-(dx**2+dy**2)/(2*22**2))
    w=w*v
    if w.sum()<1e-3:
        continue
    col=(src[y0:y1,x0:x1]*w[:,:,None]).sum((0,1))/w.sum()
    out[y,x]=col
cv2.imwrite('bg_weighted.png', np.clip(out,0,255).astype(np.uint8))

def clahe_zoom(img, name):
    c=np.clip(img[430:565,920:1040],0,255).astype(np.uint8)
    lab=cv2.cvtColor(c,cv2.COLOR_BGR2LAB)
    lab[:,:,0]=cv2.createCLAHE(2.5,(8,8)).apply(lab[:,:,0])
    cv2.imwrite(name, cv2.resize(cv2.cvtColor(lab,cv2.COLOR_LAB2BGR),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))
clahe_zoom(out,'z_bg_weighted.png')
cv2.imwrite('z_bg_weighted_raw.png', cv2.resize(np.clip(out[430:565,920:1040],0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))
print('done')
