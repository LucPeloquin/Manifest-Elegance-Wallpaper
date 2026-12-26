import numpy as np, cv2
from geom import *
M = cv2.imread('../master_1920x1080.jpg').astype(np.float32)
mask = cv2.imread('hand_removal_mask.png',0) > 0
H,W = M.shape[:2]
ys,xs = np.mgrid[0:H,0:W]
poly=np.load('../glass_poly.npy')
dial=np.zeros((H,W),np.uint8)
cv2.fillPoly(dial,[poly.astype(np.int32)],1)
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
# valid source pixels: dial, not hand mask, not hub, not too close to frame
valid=(dial>0)&(~mask)&(rad>20.5)
# erode dial to avoid frame
dial_er=cv2.erode(dial, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
valid &= dial_er>0

src = cv2.bilateralFilter(M, 5, 12, 2)

out=M.copy()
dirv=np.array([1.,-1.]); dirv/=np.linalg.norm(dirv)

ys_m, xs_m = np.nonzero(mask)
for y,x in zip(ys_m, xs_m):
    cols=[]
    weights=[]
    for sign in (1,-1):
        for sdist in np.arange(0.7, 46, 0.7):
            xx=x+sign*dirv[0]*sdist
            yy=y+sign*dirv[1]*sdist
            ix,iy=int(round(xx)),int(round(yy))
            if ix<0 or iy<0 or ix>=W or iy>=H:
                break
            if valid[iy,ix]:
                cols.append(src[iy,ix])
                weights.append(1.0/(sdist+2))
                if len([w for w in weights])>0 and sdist>8 and sum(1 for c in cols)>6:
                    # keep collecting a bit
                    pass
    if len(cols)>=2:
        cols=np.array(cols); weights=np.array(weights)
        # weighted median per channel
        est=[]
        for c in range(3):
            order=np.argsort(cols[:,c])
            cw=np.cumsum(weights[order])
            k=np.searchsorted(cw, cw[-1]/2)
            est.append(cols[order[min(k,len(order)-1)],c])
        out[y,x]=est
    elif len(cols)==1:
        out[y,x]=cols[0]
cv2.imwrite('bg_smedian.png', np.clip(out,0,255).astype(np.uint8))

def clahe_zoom(img, name):
    c=np.clip(img[430:565,920:1040],0,255).astype(np.uint8)
    lab=cv2.cvtColor(c,cv2.COLOR_BGR2LAB)
    lab[:,:,0]=cv2.createCLAHE(2.5,(8,8)).apply(lab[:,:,0])
    cv2.imwrite(name, cv2.resize(cv2.cvtColor(lab,cv2.COLOR_LAB2BGR),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))
clahe_zoom(out,'z_bg_smedian.png')
print('valid', valid.sum())
