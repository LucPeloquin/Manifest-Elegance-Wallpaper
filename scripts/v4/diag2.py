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
hour_a=ha.copy()
hour_a[(mb)&(ma>0.15)]=0
shift=34
mapx=xs.copy(); mapy=(ys-shift).astype(np.float32)
ha_s=cv2.remap(hour_a,mapx,mapy,cv2.INTER_LINEAR)
src_ok=cv2.remap((hour_a>0.4).astype(np.float32),mapx,mapy,cv2.INTER_LINEAR)>0.5
over=hb & mb & (rad>19)
fill=over & src_ok & (hour_a<0.2)
hour_a_f=hour_a.copy(); hour_a_f[fill]=ha_s[fill]
def z(img): return cv2.resize(np.clip(img[400:650,860:1060],0,255).astype(np.uint8),None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)
def g(a): return np.repeat((a*255)[:,:,None],3,2)
panels=[g(ha),g(hour_a),g(hour_a_f),g(ma),g(hb.astype(float)),g(mb.astype(float))]
cv2.imwrite('diag_alphas2.png',np.hstack([z(p) for p in panels]))
# sprites
gray=np.full_like(M,70)
def spr(F,a): return F*a[:,:,None]+gray*(1-a[:,:,None])
cv2.imwrite('diag_sprites.png',np.hstack([z(spr(M,ha)),z(spr(Frep,ha)),z(spr(M,hour_a_f)),z(spr(M,ma))]))
