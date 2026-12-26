import numpy as np,cv2
from common import *
M,B0=load()
B=cv2.imread('background_plate.png').astype(np.float32)
H,W=M.shape[:2]
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
ha=np.load('ha1.npy'); ma=np.load('ma1.npy')
hb=np.load('hour_body.npy'); mb=np.load('minute_body.npy')
hour_a=ha.copy(); min_a=ma.copy()
hour_a[(mb)&(ma>0.15)]=0
shift=34
mapx=xs.copy(); mapy=(ys-shift).astype(np.float32)
ha_s=cv2.remap(hour_a,mapx,mapy,cv2.INTER_LINEAR)
M_s=cv2.remap(M,mapx,mapy,cv2.INTER_LINEAR)
src_ok=cv2.remap((hour_a>0.4).astype(np.float32),mapx,mapy,cv2.INTER_LINEAR)>0.5
over=hb & mb & (rad>19)
fill=over & src_ok & (hour_a<0.2)
hour_a[fill]=ha_s[fill]
Fh=M.copy(); Fm=M.copy()
Fh[fill]=M_s[fill]

poly=np.load('glass_clip.npy').astype(np.int32)
glass=np.zeros((H,W),np.uint8); cv2.fillPoly(glass,[poly],1)
glass_a=cv2.GaussianBlur(glass.astype(np.float32),(0,0),0.8)

def rotate(img, deg_cw):
    R=cv2.getRotationMatrix2D(tuple(PIV), -deg_cw, 1.0)
    return cv2.warpAffine(img, R, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
def over(dst,color,a):
    a3=a[:,:,None]
    return color*a3+dst*(1-a3)
def render(h_ang,m_ang):
    out=B.copy()
    out=over(out, rotate(Fh,h_ang), rotate(hour_a,h_ang)*glass_a)
    out=over(out, rotate(Fm,m_ang-61.5), rotate(min_a,m_ang-61.5)*glass_a)
    hub_a=np.clip((19.6-rad)/1.4,0,1).astype(np.float32)
    out=over(out,M,hub_a)
    return np.clip(out,0,255).astype(np.uint8)
def zoom(img,name):
    cv2.imwrite(name, cv2.resize(img[420:630,890:1050],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
rec=render(0,61.5)
zoom(rec,'v_rec.png')
for name,hh,mmn in [('0900',270,0),('1010',305,60),('0440',140,240),('0735',227.5,210)]:
    zoom(render(hh,mmn), f'v_{name}.png')
print('ok')
