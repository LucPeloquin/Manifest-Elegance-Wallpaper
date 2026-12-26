import numpy as np,cv2
from common import *
M,B0=load()
B=cv2.imread('bgh_e6.png').astype(np.float32)
H,W=M.shape[:2]
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
ha=np.load('ha1.npy'); ma=np.load('ma1.npy')
hr=np.load('hour_ring.npy'); mr=np.load('minute_ring.npy')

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
h_outer=sd_rr(uh,vh,-1.0,20.0,16.0,101.0,9.0)
m_outer=sd_rr(um,vm,-0.5,19.0,15.0,74.0,8.5)
h_body=(h_outer<=0.5)&(rad>18)
m_body=(m_outer<=0.5)&(rad>18)

ratio=np.clip(M/np.maximum(B,1),0.2,3.2)
# interior alpha based on deviation of ratio from 1
dev=np.abs(np.log(np.clip(ratio.mean(2),0.2,3.2)))

# full body alpha: strokes use ha/ma, interior uses soft dev
h_int=h_body & (~hr)
m_int=m_body & (~mr)

def interior_alpha(region, strength):
    a=np.clip(dev/strength,0,1)
    a=cv2.GaussianBlur(a,(0,0),0.7)
    a[~region]=0
    return a

hi=interior_alpha(h_int, 0.9)
mi=interior_alpha(m_int, 0.9)

hour_a=np.maximum(ha, hi)
min_a=np.maximum(ma, mi)
# overlap: minute body owns
hour_a[m_body & (min_a>0.05)]=0

np.save('hour_body.npy',h_body); np.save('minute_body.npy',m_body)

def rotate(img, deg_cw):
    R=cv2.getRotationMatrix2D(tuple(PIV), -deg_cw, 1.0)
    return cv2.warpAffine(img, R, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
def apply_ratio(dst, ratio_r, a):
    mod=dst*ratio_r
    a3=a[:,:,None]
    return mod*a3 + dst*(1-a3)
def render(h_ang,m_ang, bg):
    out=bg.copy()
    out=apply_ratio(out, rotate(ratio, h_ang-0.0), rotate(hour_a, h_ang-0.0))
    out=apply_ratio(out, rotate(ratio, m_ang-61.5), rotate(min_a, m_ang-61.5))
    hub_a=np.clip((19.6-rad)/1.4,0,1).astype(np.float32)
    out=out*(1-hub_a[:,:,None])+M*hub_a[:,:,None]
    return np.clip(out,0,255).astype(np.uint8)
def zoom(img,name):
    cv2.imwrite(name, cv2.resize(img[420:630,890:1050],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
zoom(render(0,61.5,B),'u_rec.png')
for name,hh,mmn in [('0900',270,0),('1010',305,60),('0440',140,240),('0735',227.5,210)]:
    zoom(render(hh,mmn,B), f'u_{name}.png')
print('ok', h_int.sum(), m_int.sum())
