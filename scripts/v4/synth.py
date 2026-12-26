import numpy as np,cv2
from common import *
M,B0=load()
B=cv2.imread('../v3/background_plate.png').astype(np.float32)
H,W=M.shape[:2]
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
ha=np.load('../v3/ha_t.npy').astype(np.float32); ma=np.load('../v3/ma_t.npy').astype(np.float32)

def local(theta):
    th=np.deg2rad(theta)
    d=np.array([np.sin(th),-np.cos(th)])
    n=np.array([np.cos(th),np.sin(th)])
    relx=xs-PIV[0]; rely=ys-PIV[1]
    u=relx*n[0]+rely*n[1]
    v=relx*d[0]+rely*d[1]
    return u,v
def sd_rr(u,v,uc,half_w,v0,v1,r):
    cy=(v0+v1)/2; hy=(v1-v0)/2
    qx=np.abs(u-uc)-(half_w-r)
    qy=np.abs(v-cy)-(hy-r)
    outside=np.sqrt(np.maximum(qx,0)**2+np.maximum(qy,0)**2)
    inside=np.minimum(np.maximum(qx,qy),0)
    return outside+inside-r
uh,vh=local(0.0)
# outer and inner shapes of hour hand
P_out=(uh,-0.9,17.3,17.0,99.3,8.0)
P_in=(uh,-0.6,9.0,25.5,91.0,5.0)
sd_o=sd_rr(uh,vh,-0.9,17.3,17.0,99.3,8.0)
sd_i=sd_rr(uh,vh,-0.6,9.0,25.5,91.0,5.0)
# ring alpha
a_geo=np.clip(0.5-sd_o/1.3,0,1)*np.clip(0.5+sd_i/1.3,0,1)
# color profile: distance from outer edge
t=-sd_o  # depth inside outer boundary
# profile from right rail: depth 0..8
prof_d=np.array([0,1,2,3,4,5,6,7,8],np.float32)
prof_c=np.array([[150,160,140],[200,215,190],[230,245,220],[242,252,235],[235,248,225],[215,230,205],[190,205,180],[170,185,160],[160,175,150]],np.float32)
col=np.zeros_like(M)
for c in range(3):
    col[:,:,c]=np.interp(np.clip(t,0,8),prof_d,prof_c[:,c])
np.save('hour_geo_alpha.npy',a_geo.astype(np.float32))
np.save('hour_geo_col.npy',col.astype(np.float32))
gray=np.full_like(M,60)
def zz(img): return cv2.resize(np.clip(img[425:535,925:985],0,255).astype(np.uint8),None,fx=5,fy=5,interpolation=cv2.INTER_NEAREST)
cv2.imwrite('synth_spr.png',np.hstack([zz(M),zz(M*ha[:,:,None]+gray*(1-ha[:,:,None])),zz(col*a_geo[:,:,None]+gray*(1-a_geo[:,:,None])),zz(col*ha[:,:,None]+gray*(1-ha[:,:,None])),zz(np.repeat((a_geo*255)[:,:,None],3,2))]))
