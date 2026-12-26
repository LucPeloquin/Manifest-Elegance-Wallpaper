import numpy as np, cv2
from geom import *
M = cv2.imread('../master_1920x1080.jpg')
H,W = M.shape[:2]
uh,vh = grid_local(HOUR_ANG)
um,vm = grid_local(MIN_ANG)

def ring(u,v, outer, inner):
    so = sd_round_rect(u,v,*outer)
    si = sd_round_rect(u,v,*inner)
    return (so <= 0) & (si >= 0)

# outer includes shadow margin; inner excludes hole but includes inner dark rim
hour_outer = (19.0, 8.0, 98.5, 10.0)
hour_inner = (6.6, 24.0, 85.5, 4.0)
min_outer = (18.6, 8.0, 78.5, 9.5)
min_inner = (6.4, 22.0, 66.5, 4.0)

hm = ring(uh,vh,hour_outer,hour_inner)
mm = ring(um,vm,min_outer,min_inner)

ys,xs = np.mgrid[0:H,0:W]
rad = np.sqrt((xs-PIV[0])**2 + (ys-PIV[1])**2)
hub = rad < 19.5
mask = (hm | mm) & (~hub)
mask_u8 = mask.astype(np.uint8)*255
# dilate a touch
mask_u8 = cv2.dilate(mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
mask_u8[hub] = 0
cv2.imwrite('hand_removal_mask.png', mask_u8)

bg_ns = cv2.inpaint(M, mask_u8, 5, cv2.INPAINT_NS)
bg_te = cv2.inpaint(M, mask_u8, 5, cv2.INPAINT_TELEA)
cv2.imwrite('bg_ns.png', bg_ns)
cv2.imwrite('bg_telea.png', bg_te)

def zoom(img, name):
    cv2.imwrite(name, cv2.resize(img[420:630,890:1050], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
zoom(bg_ns,'z_bg_ns.png')
zoom(bg_te,'z_bg_telea.png')
ov=M.copy(); ov[mask_u8>0] = (0,0,255)
zoom(ov,'z_mask.png')
print('mask px', (mask_u8>0).sum())
