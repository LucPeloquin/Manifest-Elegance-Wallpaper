import numpy as np, cv2
from geom import *

M = cv2.imread('../master_1920x1080.jpg').astype(np.float32)
B = cv2.imread('bg_weighted.png').astype(np.float32)
H,W = M.shape[:2]
alpha = np.load('alpha_raw.npy')
F = np.load('F_raw.npy')
hm = np.load('hour_ring.npy')
mm = np.load('minute_ring.npy')
ys,xs = np.mgrid[0:H,0:W]
rad = np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
hub = rad < 19.2

# hour owns hour ring outside minute ring
hour_own = hm & (~mm) & (~hub)
min_own = mm & (~hub)

ha = np.zeros_like(alpha); ma = np.zeros_like(alpha)
ha[hour_own] = alpha[hour_own]
ma[min_own] = alpha[min_own]

# reconstruct missing hour right stroke in overlap by copying from same u at higher v
uh, vh = grid_local(HOUR_ANG)
# overlap region
over = hm & mm & (~hub)
# For each overlap pixel, sample hour sprite from v+offset? Better: use profile from v around 40-55
# We'll fill by sampling along the hour axis from a visible reference v_ref mapped by same u.
# Choose reference shift so source is above overlap.

def sample_map(img, mapx, mapy):
    return cv2.remap(img, mapx.astype(np.float32), mapy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

# Build coordinate maps: for overlap, source point = point shifted upward along hour axis by SHIFT
# hour axis up is negative y. shift up by 28 px
SHIFT = 30.0
src_x = xs.astype(np.float32)
src_y = (ys - SHIFT).astype(np.float32)  # upward
ha_shift = sample_map(ha, src_x, src_y)
F_shift = sample_map(F, src_x, src_y)

# only fill overlap where shifted source is hour-owned and visible
src_hour = sample_map(hour_own.astype(np.float32), src_x, src_y) > 0.5
fill = over & src_hour
ha[fill] = ha_shift[fill]
F_fill = F.copy()
F_fill[fill] = F_shift[fill]
F = F_fill

np.save('hour_alpha.npy', ha)
np.save('minute_alpha.npy', ma)
np.save('hand_F.npy', F)

def rotate(img, deg_cw):
    R = cv2.getRotationMatrix2D(tuple(PIV), -deg_cw, 1.0)
    return cv2.warpAffine(img, R, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

def over(dst, color, a):
    a3 = a[:,:,None]
    return color*a3 + dst*(1-a3)

def render(hour_t, minute_t, relight=False):
    # target angles clockwise from 12
    h_ang = hour_t
    m_ang = minute_t
    hr = h_ang - HOUR_ANG
    mr = m_ang - MIN_ANG
    ha_r = rotate(ha, hr)
    ma_r = rotate(ma, mr)
    Fh_r = rotate(F, hr)
    Fm_r = rotate(F, mr)
    out = B.copy()
    out = over(out, Fh_r, ha_r)
    out = over(out, Fm_r, ma_r)
    # hub from original on top
    hub_a = np.clip((20.4 - rad)/1.6, 0, 1).astype(np.float32)
    out = over(out, M, hub_a)
    return np.clip(out,0,255).astype(np.uint8)

def zoom(img, name):
    cv2.imwrite(name, cv2.resize(img[420:630,890:1050], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))

# original pose: hour ~0, minute ~61.5
rec = render(0, 61.5)
cv2.imwrite('recomposite_original.png', rec)
zoom(rec, 'z_rec.png')

# 9:00 hour 270, minute 0
p = render(270, 0)
cv2.imwrite('preview_0900.png', p)
zoom(p, 'z_0900.png')

# 10:10 hour 305, minute 60
p = render(30*10 + 0.5*10, 60)
cv2.imwrite('preview_1010.png', p)
zoom(p, 'z_1010.png')

# sprite previews
def sprite_preview(a, name):
    gray=np.full_like(M, 70)
    comp=a[:,:,None]*F + (1-a[:,:,None])*gray
    zoom(comp.astype(np.uint8), name)
sprite_preview(ha, 'hour_hand_sprite_preview.png')
sprite_preview(ma, 'minute_hand_sprite_preview.png')
print('done')
