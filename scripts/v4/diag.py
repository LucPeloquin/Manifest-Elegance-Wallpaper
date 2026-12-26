import numpy as np,cv2
from common import *
M,B0=load()
B=cv2.imread('../v3/background_plate.png').astype(np.float32)
H,W=M.shape[:2]
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
ha=np.load('../v3/ha_t.npy'); ma=np.load('../v3/ma_t.npy')
hb=np.load('../v3/hour_body.npy'); mb=np.load('../v3/minute_body.npy')
Frep=np.load('../v3/Fh_repair.npy')
poly=np.load('../v3/glass_clip.npy').astype(np.int32)
glass=np.zeros((H,W),np.uint8); cv2.fillPoly(glass,[poly],1)
def rot(img,d):
    R=cv2.getRotationMatrix2D(tuple(PIV),-d,1.0)
    return cv2.warpAffine(img,R,(W,H),flags=cv2.INTER_LINEAR)
def z(img): return cv2.resize(img[420:630,890:1050],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
# glass boundary drawn on master
v=M.copy(); cv2.polylines(v,[poly],True,(0,0,255),1)
rows=[]
for name,hh,mm in [('orig',0,61.5),('0900',270,0),('0440',140,240),('0735',227.5,210)]:
    a=np.clip(rot(ha,hh)+rot(ma,mm-61.5),0,1)
    vis=np.repeat((a*255)[:,:,None],3,2)
    cv2.polylines(vis,[poly],True,(0,0,255),1)
    rows.append(np.hstack([z(vis)]))
cv2.imwrite('diag_alpha_rot.png',np.vstack(rows).astype(np.uint8))
v2=B.copy(); cv2.polylines(v2,[poly],True,(0,0,255),1)
cv2.imwrite('diag_glass_bg.png',z(v2).astype(np.uint8))
cv2.imwrite('diag_glass_master.png',z(v).astype(np.uint8))
