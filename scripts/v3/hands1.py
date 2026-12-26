import numpy as np,cv2
from common import *
M,B0=load()
B=cv2.imread('bgh_e6.png').astype(np.float32)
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
# hour outer and inner
h_outer=sd_rr(uh,vh,-1.0,20.0,16.0,101.0,9.0)
h_inner=sd_rr(uh,vh,-0.5,8.5,27.0,90.0,5.0)
# minute
m_outer=sd_rr(um,vm,-0.5,19.0,15.0,74.0,8.5)
m_inner=sd_rr(um,vm,0.0,7.5,25.0,64.0,4.5)

def ring(outer,inner):
    return (outer<=1.5)&(inner>=-1.5)

hr=ring(h_outer,h_inner)
mr=ring(m_outer,m_inner)

# visualize rings over master
vis=M.copy()
vis[hr]=vis[hr]*0.5+np.array([0,0,160])
vis[mr]=vis[mr]*0.5+np.array([0,160,0])
cv2.imwrite('rings.png',cv2.resize(np.clip(vis[420:630,890:1050],0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST))
np.save('hour_ring.npy',hr); np.save('minute_ring.npy',mr)
