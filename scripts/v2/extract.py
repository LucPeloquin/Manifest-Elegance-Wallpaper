import numpy as np, cv2
from geom import *

M = cv2.imread('../master_1920x1080.jpg').astype(np.float32)
B = cv2.imread('bg_weighted.png').astype(np.float32)
mask = cv2.imread('hand_removal_mask.png',0) > 0
H,W = mask.shape

# difference magnitude
diff = M - B
mag = np.linalg.norm(diff, axis=2)

# smooth mag
mag_s = cv2.GaussianBlur(mag, (0,0), 0.8)

# local max of mag within hand neighborhood to estimate full coverage strength
# use dilation max
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
local_max = cv2.dilate(mag_s, k)

alpha = np.zeros((H,W), np.float32)
# alpha proportional to mag / local max, but local max can be small
alpha_raw = mag_s / np.maximum(local_max, 8.0)
alpha_raw = np.clip(alpha_raw, 0, 1)
# only within mask, but feather
alpha[mask] = alpha_raw[mask]

# suppress tiny differences
alpha[mag_s < 6] = 0

# foreground
F = M.copy()
a = np.clip(alpha, 0.15, 1.0)
F = (M - (1-a)[:,:,None]*B) / a[:,:,None]
F = np.clip(F, 0, 255)

np.save('alpha_raw.npy', alpha)
np.save('F_raw.npy', F)

# preview alpha
cv2.imwrite('z_alpha.png', cv2.resize((alpha[430:565,920:1040]*255).astype(np.uint8), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))

# sprite preview on gray
gray = np.full_like(M, 80)
comp = alpha[:,:,None]*F + (1-alpha[:,:,None])*gray
cv2.imwrite('z_sprite_gray.png', cv2.resize(comp[430:565,920:1040].astype(np.uint8), None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC))
print('alpha mean in mask', alpha[mask].mean(), 'frac>0.5', (alpha[mask]>0.5).mean())
