import numpy as np, cv2

p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
H, W = p.shape[:2]

def hinterp(img, y0, y1, xl, xr, left, right):
    out = img.copy()
    for y in range(y0, y1):
        L = np.median(img[y, left[0]:left[1]], axis=0)
        R = np.median(img[y, right[0]:right[1]], axis=0)
        t = np.linspace(0, 1, xr-xl, dtype=np.float32)[:, None]
        out[y, xl:xr] = L*(1-t) + R*t
    return out

low = cv2.GaussianBlur(p, (0, 0), 2.4)
# anchors outside glow, and right anchor stops before the side tick near x=1140
bg_low = hinterp(low, 0, 156, 760, 1140, (690, 755), (1105, 1136))
bg_low = hinterp(bg_low, 908, H, 760, 1140, (690, 755), (1105, 1136))

smooth = low - bg_low
hp = p - low
kx = cv2.getGaussianKernel(3, 0.7)
ky = cv2.getGaussianKernel(41, 8.0)
coh = cv2.sepFilter2D(hp, -1, kx, ky)

mag = np.clip(smooth, 0, None).mean(2)
w = np.clip((mag - 2.0) / 8.0, 0, 1)
w = cv2.GaussianBlur(w, (0, 0), 1.0)

glow = smooth + coh * w[:, :, None]

m = np.zeros((H, W), np.float32)
m[0:152, 750:1138] = 1
m[912:H, 750:1138] = 1
m = cv2.GaussianBlur(m, (0, 0), 1.5)
m[152:912] = 0
# do not include the side tick
m[:, 1136:] = 0
glow *= m[:, :, None]

np.save('/workspace/manifest/v12/glow.npy', glow)
static = p - glow
np.save('/workspace/manifest/v12/static.npy', static)
cv2.imwrite('/workspace/manifest/v12/static_top.png', cv2.resize(np.clip(static[0:170,680:1240],0,255).astype(np.uint8), None, fx=1.7, fy=1.7, interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v12/static_bot.png', cv2.resize(np.clip(static[900:1080,680:1240],0,255).astype(np.uint8), None, fx=1.7, fy=1.7, interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v12/glow_top.png', cv2.resize(np.clip(glow[0:170,680:1240]+30,0,255).astype(np.uint8), None, fx=1.7, fy=1.7, interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v12/glow_bot.png', cv2.resize(np.clip(glow[900:1080,680:1240]+30,0,255).astype(np.uint8), None, fx=1.7, fy=1.7, interpolation=cv2.INTER_NEAREST))

g = glow.mean(2)
print('rows around line')
for y in range(30, 44):
    print(y, 'glow mean', round(float(g[y,740:1140].mean()),2), 'min', round(float(g[y,740:1140].min()),1), 'max', round(float(g[y,1140:1220].max()),1))
print('glow min', float(glow.min()), 'max', float(glow.max()))
