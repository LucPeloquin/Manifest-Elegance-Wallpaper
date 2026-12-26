import numpy as np, cv2
from geom import *

M = cv2.imread('../master_1920x1080.jpg').astype(np.float32)
B = cv2.imread('background_plate.png').astype(np.float32)
H,W=M.shape[:2]
ha=np.load('hour_alpha3.npy')
ma=np.load('minute_alpha2.npy')
Fh=np.load('hour_F3.npy')
Fm=np.load('minute_F2.npy')
ys,xs=np.mgrid[0:H,0:W]
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)

# lighting map from background luminance, smoothed
L=cv2.GaussianBlur(B.mean(2),(0,0),2.0)

# curve of hand brightness vs background luminance, from stroke samples
# use piecewise linear from measured bins
bg_pts=np.array([40,52,68,82,98,112,128,142,158,172,188],np.float32)
st_pts=np.array([135,130,139,179,176,178,196,212,233,241,247],np.float32)

def curve(l):
    return np.interp(l, bg_pts, st_pts)

def rotate(img, deg_cw, interp=cv2.INTER_LINEAR):
    R=cv2.getRotationMatrix2D(tuple(PIV), -deg_cw, 1.0)
    return cv2.warpAffine(img, R, (W,H), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

def rotate_coords(deg_cw):
    # inverse map: for destination pixel, source coordinate
    # warpAffine uses dst = R * src, so src = inv(R)*dst
    R=cv2.getRotationMatrix2D(tuple(PIV), -deg_cw, 1.0)
    inv=cv2.invertAffineTransform(R)
    sx=inv[0,0]*xs+inv[0,1]*ys+inv[0,2]
    sy=inv[1,0]*xs+inv[1,1]*ys+inv[1,2]
    return sx.astype(np.float32), sy.astype(np.float32)

def relight(F, deg_cw):
    # rotate F and source lighting
    Fr=rotate(F, deg_cw)
    Lsrc=rotate(L, deg_cw)
    sx,sy=rotate_coords(deg_cw)
    # destination lighting
    Ld=L
    cs=curve(Lsrc)
    cd=curve(Ld)
    scale=cd/np.maximum(cs,1)
    scale=np.clip(scale,0.45,1.8)
    # only where rotated content exists
    return np.clip(Fr*scale[:,:,None],0,255)

def over(dst, color, a):
    a3=a[:,:,None]
    return color*a3 + dst*(1-a3)

def render(h_ang, m_ang, do_relight=True):
    hr=h_ang-HOUR_ANG
    mr=m_ang-MIN_ANG
    out=B.copy()
    Fhr=relight(Fh, hr) if do_relight else rotate(Fh, hr)
    Fmr=relight(Fm, mr) if do_relight else rotate(Fm, mr)
    out=over(out, Fhr, rotate(ha, hr))
    out=over(out, Fmr, rotate(ma, mr))
    hub_a=np.clip((19.6-rad)/1.4,0,1).astype(np.float32)
    out=over(out, M, hub_a)
    return np.clip(out,0,255).astype(np.uint8)

def zoom(img,name):
    cv2.imwrite(name, cv2.resize(img[420:630,890:1050],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))

rec=render(0, MIN_ANG, True)
cv2.imwrite('recomposite_original.png', rec)
zoom(rec,'z_rec.png')

for name,hh,mmn in [
    ('0900',270,0),
    ('1010',30*10+0.5*10,60),
    ('0440',30*4+0.5*40,6*40),
    ('0735',30*7+0.5*35,6*35),
]:
    p=render(hh, mmn, True)
    cv2.imwrite(f'preview_{name}.png', p)
    zoom(p, f'z_{name}.png')
    p2=render(hh, mmn, False)
    cv2.imwrite(f'preview_{name}_norel.png', p2)
    zoom(p2, f'z_{name}_norel.png')

# save layers
def save_rgba(F,a,name):
    rgba=np.dstack([np.clip(F,0,255), np.clip(a*255,0,255)]).astype(np.uint8)
    cv2.imwrite(name, rgba)
save_rgba(Fh, ha, 'hour_hand_rgba.png')
save_rgba(Fm, ma, 'minute_hand_rgba.png')
cv2.imwrite('background_plate.png', np.clip(B,0,255).astype(np.uint8))

def sprite(a,F,name):
    gray=np.full_like(M,70)
    comp=a[:,:,None]*F+(1-a[:,:,None])*gray
    zoom(comp.astype(np.uint8), name)
sprite(ha,Fh,'hour_hand_sprite_preview.png')
sprite(ma,Fm,'minute_hand_sprite_preview.png')
print('rendered')
