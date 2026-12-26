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
hour_a=ha.copy(); min_a=ma.copy()
hour_a[(mb)&(ma>0.15)]=0
shift=34
mapx=xs.copy(); mapy=(ys-shift).astype(np.float32)
ha_s=cv2.remap(hour_a,mapx,mapy,cv2.INTER_LINEAR)
src_ok=cv2.remap((hour_a>0.4).astype(np.float32),mapx,mapy,cv2.INTER_LINEAR)>0.5
over=hb & mb & (rad>19)
fill=over & src_ok & (hour_a<0.2)
hour_a[fill]=ha_s[fill]
Fh=M.copy(); Fm=M.copy()
Fh_rep=Frep.copy()
Ms=cv2.remap(M,mapx,mapy,cv2.INTER_LINEAR)
Mrs=cv2.remap(Frep,mapx,mapy,cv2.INTER_LINEAR)
Fh[fill]=Ms[fill]
Fh_rep[fill]=Mrs[fill]

poly=np.load('../v3/glass_clip.npy').astype(np.int32)
glass=np.zeros((H,W),np.uint8); cv2.fillPoly(glass,[poly],1)
glass_a=cv2.GaussianBlur(glass.astype(np.float32),(0,0),0.7)
GLASS_ON=int(__import__("os").environ.get("GLASS_ON","1"))
if not GLASS_ON: glass_a=np.ones_like(glass_a)

def rotate(img, deg_cw):
    R=cv2.getRotationMatrix2D(tuple(PIV), -deg_cw, 1.0)
    return cv2.warpAffine(img, R, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
def over(dst,color,a):
    return color*a[:,:,None]+dst*(1-a[:,:,None])
def angdiff(a,b):
    d=(a-b+180)%360-180
    return abs(d)
def render(h_ang,m_ang):
    out=B.copy()
    # blend repaired hour as soon as it moves
    t=np.clip(angdiff(h_ang,0)/8.0,0,1)
    Fh_use=Fh*(1-t)+Fh_rep*t
    out=over(out, rotate(Fh_use,h_ang), rotate(hour_a,h_ang)*glass_a)
    out=over(out, rotate(Fm,m_ang-61.5), rotate(min_a,m_ang-61.5)*glass_a)
    hub_a=np.clip((19.6-rad)/1.4,0,1).astype(np.float32)
    out=over(out,M,hub_a)
    return np.clip(out,0,255).astype(np.uint8)

def zoom(img,name):
    cv2.imwrite(name, cv2.resize(img[420:630,890:1050],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
rec=render(0,61.5)
cv2.imwrite('recomposite_original.png',rec); zoom(rec,'zoom_recomposite_original.png')
for name,hh,mmn in [('0900',270,0),('1010',30*10+0.5*10,60),('0440',30*4+0.5*40,6*40),('0735',30*7+0.5*35,6*35)]:
    p=render(hh,mmn)
    cv2.imwrite(f'preview_{name}.png',p); zoom(p,f'zoom_{name}.png')
    cv2.imwrite(f'wide_{name}.png',cv2.resize(p[400:650,840:1070],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
cv2.imwrite('background_plate.png',np.clip(B,0,255).astype(np.uint8))
cv2.imwrite('zoom_background_plate.png', cv2.resize(np.clip(B[420:630,890:1050],0,255).astype(np.uint8),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
print('done')
