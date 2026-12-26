import numpy as np,cv2
from common import *
M,B0=load()
H,W=M.shape[:2]
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)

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
um,vm=local(61.5)
# tighter outer
h_outer=sd_rr(uh,vh,-1.0,17.2,18.0,99.5,8.0)
h_inner=sd_rr(uh,vh,-0.5,9.2,26.0,91.0,5.0)
m_outer=sd_rr(um,vm,-0.5,16.8,16.0,73.0,8.0)
m_inner=sd_rr(um,vm,0.0,8.0,24.0,65.0,4.5)
def soft(sd, w=1.2):
    return np.clip(0.5 - sd/w, 0, 1)
hring=soft(h_outer)*soft(-h_inner)
mring=soft(m_outer)*soft(-m_inner)
ha=np.load('ha1.npy')*hring
ma=np.load('ma1.npy')*mring
np.save('ha_t.npy',ha); np.save('ma_t.npy',ma)
vis=M.copy()
vis=vis*(1-0.6*ha[:,:,None])+np.array([0,0,255])*(0.6*ha[:,:,None])
cv2.imwrite('ha_t.png',cv2.resize(np.clip(vis[420:630,890:1050],0,255).astype(np.uint8),None,fx=4,fy=4))
vis=M.copy()
vis=vis*(1-0.6*ma[:,:,None])+np.array([0,255,0])*(0.6*ma[:,:,None])
cv2.imwrite('ma_t.png',cv2.resize(np.clip(vis[420:630,890:1050],0,255).astype(np.uint8),None,fx=4,fy=4))
print('ok')
