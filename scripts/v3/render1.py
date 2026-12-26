import numpy as np,cv2
from common import *
M,B0=load()
B=cv2.imread('bgh_e6.png').astype(np.float32)
# grain
G=cv2.imread('bg_grainF0.6.png').astype(np.float32)
# rebuild grain on e6 low
low6=cv2.GaussianBlur(B,(0,0),2.5)
# use F0.6 grain which was based on d4. Instead add synthesized grain later.
H,W=M.shape[:2]
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
ha=np.load('ha1.npy'); ma=np.load('ma1.npy')
hr=np.load('hour_ring.npy'); mr=np.load('minute_ring.npy')

def unmix(a):
    aa=np.clip(a,0.25,1)[:,:,None]
    F=(M-(1-aa)*B)/aa
    F=np.clip(F,0,255)
    # where alpha high use unmix, else master
    w=np.clip((a-0.3)/0.4,0,1)[:,:,None]
    F=w*F+(1-w)*M
    return F
Fh=unmix(ha); Fm=unmix(ma)

# split ownership
hour_a=ha.copy(); min_a=ma.copy()
# minute owns overlap
hour_a[mr & (ma>0.15)] = 0

def rotate(img, deg_cw):
    R=cv2.getRotationMatrix2D(tuple(PIV), -deg_cw, 1.0)
    return cv2.warpAffine(img, R, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

def over(dst,color,a):
    a3=a[:,:,None]
    return color*a3+dst*(1-a3)

BG=B
def render(h_ang,m_ang):
    hr_=h_ang-0.0
    mr_=m_ang-61.5
    out=BG.copy()
    out=over(out, rotate(Fh,hr_), rotate(hour_a,hr_))
    out=over(out, rotate(Fm,mr_), rotate(min_a,mr_))
    hub_a=np.clip((19.6-rad)/1.4,0,1).astype(np.float32)
    out=over(out,M,hub_a)
    return np.clip(out,0,255).astype(np.uint8)

def zoom(img,name):
    cv2.imwrite(name, cv2.resize(img[420:630,890:1050],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))

rec=render(0,61.5)
cv2.imwrite('recomposite_original.png',rec); zoom(rec,'zoom_recomposite_original.png')
for name,hh,mmn in [('0900',270,0),('1010',305,60),('0440',30*4+0.5*40,6*40),('0735',30*7+0.5*35,6*35)]:
    p=render(hh,mmn)
    cv2.imwrite(f'preview_{name}.png',p); zoom(p,f'zoom_{name}.png')
cv2.imwrite('background_plate.png',np.clip(BG,0,255).astype(np.uint8))
zoom(np.clip(BG,0,255).astype(np.uint8),'zoom_background_plate.png')
print('ok')
