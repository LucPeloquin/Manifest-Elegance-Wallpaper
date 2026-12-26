import numpy as np,cv2,sys
from common import *
M,B0=load()
B=cv2.imread('../v3/background_plate.png').astype(np.float32)
H,W=M.shape[:2]
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
ha=np.load('../v3/ha_t.npy'); ma=np.load('../v3/ma_t.npy')
hb=np.load('../v3/hour_body.npy'); mb=np.load('../v3/minute_body.npy')
Frep=np.load('../v3/Fh_repair.npy')
hour_a=ha.copy(); min_a=ma.copy()
hour_a[(mb)&(ma>0.15)]=0
shift=34
mapx=xs.copy(); mapy=(ys-shift).astype(np.float32)
ha_s=cv2.remap(hour_a,mapx,mapy,cv2.INTER_LINEAR)
src_ok=cv2.remap((hour_a>0.4).astype(np.float32),mapx,mapy,cv2.INTER_LINEAR)>0.5
over=hb & mb & (rad>19)
fill=over & src_ok & (hour_a<0.2)
hour_a[fill]=ha_s[fill]
Fh=M.copy(); Fm=M.copy(); Fh_rep=Frep.copy()
Ms=cv2.remap(M,mapx,mapy,cv2.INTER_LINEAR); Mrs=cv2.remap(Frep,mapx,mapy,cv2.INTER_LINEAR)
Fh[fill]=Ms[fill]; Fh_rep[fill]=Mrs[fill]
def rotate(img, deg_cw):
    R=cv2.getRotationMatrix2D(tuple(PIV), -deg_cw, 1.0)
    return cv2.warpAffine(img, R, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
def ov(dst,color,a): return color*a[:,:,None]+dst*(1-a[:,:,None])
def z(img): return cv2.resize(np.clip(img[400:650,840:1070],0,255).astype(np.uint8),None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
hub_a=np.clip((19.6-rad)/1.4,0,1).astype(np.float32)
rows=[]
for ang in [270,140,227.5]:
    ps=[]
    for F in [Fh,Fh_rep]:
        o=ov(B.copy(),rotate(F,ang),rotate(hour_a,ang)); o=ov(o,M,hub_a); ps.append(z(o))
    o=ov(B.copy(),rotate(Fm,ang),rotate(min_a,ang)); o=ov(o,M,hub_a); ps.append(z(o))
    rows.append(np.hstack(ps))
cv2.imwrite('diag_single.png',np.vstack(rows))
