import numpy as np, cv2
from geom import *
M = cv2.imread('../master_1920x1080.jpg').astype(np.float32)
mask = cv2.imread('hand_removal_mask.png',0) > 0
H,W = mask.shape

def directional_fill(img, mask, direction, max_steps=80):
    d = np.array(direction, np.float32)
    d = d / np.linalg.norm(d)
    out = img.copy()
    ys, xs = np.nonzero(mask)
    for y,x in zip(ys, xs):
        samples = []
        for sign in (1, -1):
            found = None
            for s in np.arange(0.5, max_steps, 0.5):
                xx = x + sign*d[0]*s
                yy = y + sign*d[1]*s
                ix, iy = int(round(xx)), int(round(yy))
                if ix<0 or iy<0 or ix>=W or iy>=H:
                    break
                if not mask[iy, ix]:
                    # bilinear
                    col = cv2.getRectSubPix(img, (1,1), (float(xx), float(yy)))[0,0]
                    found = (s, col)
                    break
            samples.append(found)
        a, b = samples
        if a and b:
            wa = b[0]; wb = a[0]
            out[y,x] = (a[1]*wa + b[1]*wb) / (wa+wb)
        elif a:
            out[y,x] = a[1]
        elif b:
            out[y,x] = b[1]
    return out

bg = directional_fill(M, mask, (1,-1))
cv2.imwrite('bg_dir.png', np.clip(bg,0,255).astype(np.uint8))
cv2.imwrite('z_bg_dir.png', cv2.resize(np.clip(bg[430:560,925:1035],0,255).astype(np.uint8), None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC))

# also perpendicular direction
bg2 = directional_fill(M, mask, (1,1))
cv2.imwrite('z_bg_dirperp.png', cv2.resize(np.clip(bg2[430:560,925:1035],0,255).astype(np.uint8), None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC))
