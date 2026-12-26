import numpy as np,cv2
from common import *
M,B0=load()
B=cv2.imread('bgh_e6.png').astype(np.float32)
H,W=M.shape[:2]
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
ha=np.load('ha1.npy'); ma=np.load('ma1.npy')
hr=np.load('hour_ring.npy'); mr=np.load('minute_ring.npy')

# ratio maps
ratio=M/np.maximum(B,1)
ratio=np.clip(ratio,0.15,3.5)

hour_a=ha.copy(); min_a=ma.copy()
hour_a[mr & (ma>0.2)]=0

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

rec=render(0,61.5,B)
zoom(rec,'t_rec.png')
for name,hh,mmn in [('0900',270,0),('1010',305,60),('0440',140,240),('0735',227.5,210)]:
    zoom(render(hh,mmn,B), f't_{name}.png')
print('ok')
