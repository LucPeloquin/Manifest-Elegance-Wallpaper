import numpy as np, cv2
from geom import *

M = cv2.imread('../master_1920x1080.jpg').astype(np.float32)
B = cv2.imread('background_plate.png').astype(np.float32)
H,W=M.shape[:2]
alpha=np.load('alpha_rings.npy')
F=np.load('F2.npy')
hm=np.load('hour_ring2.npy')
mm=np.load('minute_ring2.npy')
ys,xs=np.mgrid[0:H,0:W]
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
hub=rad<18.4

hour_own = hm & (~mm) & (~hub)
min_own = mm & (~hub)
over = hm & mm & (~hub)

ha=np.zeros_like(alpha); ma=np.zeros_like(alpha)
ha[hour_own]=alpha[hour_own]
ma[min_own]=alpha[min_own]
Fh=F.copy(); Fm=F.copy()

# reconstruct hour in overlap by sampling along hour axis from visible part
# shift upward (toward tip) by SHIFT pixels in image y, since hour is vertical
SHIFT=32.0
mapx=xs.astype(np.float32)
mapy=(ys-SHIFT).astype(np.float32)
ha_s=cv2.remap(ha, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
Fh_s=cv2.remap(Fh, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
src_ok=cv2.remap(hour_own.astype(np.float32), mapx, mapy, cv2.INTER_LINEAR)>0.5
fill=over & src_ok
ha[fill]=ha_s[fill]
Fh[fill]=Fh_s[fill]

# if some overlap not filled, try other shift
for SHIFT in (24,40,48):
    mapy=(ys-SHIFT).astype(np.float32)
    ha_s=cv2.remap(ha, mapx, mapy, cv2.INTER_LINEAR)
    Fh_s=cv2.remap(Fh, mapx, mapy, cv2.INTER_LINEAR)
    src_ok=cv2.remap(hour_own.astype(np.float32), mapx, mapy, cv2.INTER_LINEAR)>0.5
    fill=over & src_ok & (ha<0.05)
    ha[fill]=ha_s[fill]
    Fh[fill]=Fh_s[fill]

np.save('hour_alpha2.npy', ha)
np.save('minute_alpha2.npy', ma)
np.save('hour_F2.npy', Fh)
np.save('minute_F2.npy', Fm)

def rotate(img, deg_cw):
    R=cv2.getRotationMatrix2D(tuple(PIV), -deg_cw, 1.0)
    return cv2.warpAffine(img, R, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

def over(dst, color, a):
    a3=a[:,:,None]
    return color*a3 + dst*(1-a3)

def render(h_ang, m_ang):
    hr=h_ang-HOUR_ANG
    mr=m_ang-MIN_ANG
    out=B.copy()
    out=over(out, rotate(Fh, hr), rotate(ha, hr))
    out=over(out, rotate(Fm, mr), rotate(ma, mr))
    hub_a=np.clip((19.6-rad)/1.4,0,1).astype(np.float32)
    out=over(out, M, hub_a)
    return np.clip(out,0,255).astype(np.uint8)

def zoom(img,name):
    cv2.imwrite(name, cv2.resize(img[420:630,890:1050],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))

rec=render(0, MIN_ANG)
cv2.imwrite('recomposite_original.png', rec)
zoom(rec,'z_rec.png')
for name,hh,mmn in [('0900',270,0),('1010',305,60),('0440',30*4+0.5*40,6*40),('0735',30*7+0.5*35,6*35)]:
    p=render(hh, mmn)
    cv2.imwrite(f'preview_{name}.png', p)
    zoom(p, f'z_{name}.png')

def sprite(a,F,name):
    gray=np.full_like(M,70)
    comp=a[:,:,None]*F+(1-a[:,:,None])*gray
    zoom(comp.astype(np.uint8), name)
sprite(ha,Fh,'hour_hand_sprite_preview.png')
sprite(ma,Fm,'minute_hand_sprite_preview.png')
print('overlap', over.sum(), 'filled', (over & (ha>0.05)).sum())
