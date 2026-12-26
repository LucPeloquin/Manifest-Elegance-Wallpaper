import numpy as np,cv2
from common import *
M,B0=load()
B=cv2.imread('background_plate.png').astype(np.float32)
H,W=M.shape[:2]
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
ha=np.load('ha1.npy'); ma=np.load('ma1.npy')
hr=np.load('hour_ring.npy'); mr=np.load('minute_ring.npy')
hb=np.load('hour_body.npy'); mb=np.load('minute_body.npy')

ratio=np.clip(M/np.maximum(B,1),0.15,3.5)

hour_a=ha.copy(); min_a=ma.copy()
# minute on top in overlap
hour_a[(mb)&(ma>0.15)]=0

# reconstruct hour in overlap by shifting along hour axis (vertical)
# source above overlap
shift=34
mapx=xs.copy(); mapy=(ys-shift).astype(np.float32)
ha_s=cv2.remap(hour_a,mapx,mapy,cv2.INTER_LINEAR)
r_s=cv2.remap(ratio,mapx,mapy,cv2.INTER_LINEAR)
src_ok=cv2.remap((hour_a>0.4).astype(np.float32),mapx,mapy,cv2.INTER_LINEAR)>0.5
over=hb & mb & (rad>19)
fill=over & src_ok & (hour_a<0.2)
hour_a[fill]=ha_s[fill]
ratio_h=ratio.copy()
ratio_h[fill]=r_s[fill]
print('overlap fill', fill.sum(), 'over', over.sum())

poly=np.load('glass_clip.npy').astype(np.int32)
glass=np.zeros((H,W),np.uint8); cv2.fillPoly(glass,[poly],1)
glass_a=cv2.GaussianBlur(glass.astype(np.float32),(0,0),0.8)

def rotate(img, deg_cw):
    R=cv2.getRotationMatrix2D(tuple(PIV), -deg_cw, 1.0)
    return cv2.warpAffine(img, R, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
def apply_ratio(dst, ratio_r, a):
    mod=np.clip(dst*ratio_r,0,255)
    a3=a[:,:,None]
    return mod*a3 + dst*(1-a3)
def render(h_ang,m_ang):
    out=B.copy()
    ha_r=rotate(hour_a, h_ang)*glass_a
    ma_r=rotate(min_a, m_ang-61.5)*glass_a
    out=apply_ratio(out, rotate(ratio_h, h_ang), ha_r)
    out=apply_ratio(out, rotate(ratio, m_ang-61.5), ma_r)
    hub_a=np.clip((19.6-rad)/1.4,0,1).astype(np.float32)
    out=out*(1-hub_a[:,:,None])+M*hub_a[:,:,None]
    return np.clip(out,0,255).astype(np.uint8)
def zoom(img,name):
    cv2.imwrite(name, cv2.resize(img[420:630,890:1050],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))

rec=render(0,61.5)
cv2.imwrite('recomposite_original.png',rec); zoom(rec,'zoom_recomposite_original.png')
for name,hh,mmn in [('0900',270,0),('1010',30*10+0.5*10,60),('0440',30*4+0.5*40,6*40),('0735',30*7+0.5*35,6*35)]:
    p=render(hh,mmn)
    cv2.imwrite(f'preview_{name}.png',p); zoom(p,f'zoom_{name}.png')
cv2.imwrite('zoom_background_plate.png', cv2.resize(np.clip(B[420:630,890:1050],0,255).astype(np.uint8),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
print('rendered')
