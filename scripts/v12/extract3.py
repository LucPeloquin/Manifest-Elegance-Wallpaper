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
bg_low = hinterp(low, 0, 156, 760, 1140, (690, 755), (1105, 1136))
bg_low = hinterp(bg_low, 908, H, 760, 1140, (690, 755), (1105, 1136))
smooth = low - bg_low

k = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1))
th = cv2.morphologyEx(p, cv2.MORPH_TOPHAT, k)
ky = cv2.getGaussianKernel(31, 6).astype(np.float32)
kx = np.array([1.0], np.float32)
coh = cv2.sepFilter2D(th, -1, kx, ky)

mag = np.clip(smooth, 0, None).mean(2)
w = np.clip((mag - 1.5) / 6.0, 0, 1)
w = cv2.GaussianBlur(w, (0, 0), 1.2)

# Also a filament weight: coherent tophat itself, so thin filaments outside smooth glow still count
fw = np.clip((coh.mean(2) - 4.0) / 8.0, 0, 1)
fw = cv2.GaussianBlur(fw, (0, 0), 0.8)
weight = np.maximum(w, fw)

glow = smooth + coh * weight[:, :, None]

m = np.zeros((H, W), np.float32)
m[0:152, 750:1138] = 1
m[912:H, 750:1138] = 1
m = cv2.GaussianBlur(m, (0, 0), 1.5)
m[152:912] = 0
m[:, 1136:] = 0
glow *= m[:, :, None]

np.save('/workspace/manifest/v12/glow.npy', glow)
static = p - glow
np.save('/workspace/manifest/v12/static.npy', static)
bgm = cv2.medianBlur(np.clip(static, 0, 255).astype(np.uint8), 21).astype(np.float32)
dev = static - bgm
cv2.imwrite('/workspace/manifest/v12/static_dev_top.png', cv2.resize(np.clip(dev[0:160,780:1140]*4+128,0,255).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v12/static_dev_bot.png', cv2.resize(np.clip(dev[920:1080,780:1140]*4+128,0,255).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v12/static_top.png', cv2.resize(np.clip(static[0:170,680:1240],0,255).astype(np.uint8), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v12/static_bot.png', cv2.resize(np.clip(static[900:1080,680:1240],0,255).astype(np.uint8), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v12/glow_top.png', cv2.resize(np.clip(glow[0:170,680:1240]+30,0,255).astype(np.uint8), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST))

for y,x in [(60,996),(100,1000),(130,997),(120,998)]:
    print(y, x, 'p', round(float(p[y,x].mean()),1), 'static', round(float(static[y,x].mean()),1), 'glow', round(float(glow[y,x].mean()),1))

def hp(a):
    return a - cv2.GaussianBlur(a, (0,0), 1.3)
def corr(u, v):
    u = u.ravel()-u.mean(); v=v.ravel()-v.mean()
    den = np.sqrt((u*u).sum()*(v*v).sum())
    return float((u*v).sum()/den) if den else 0.0
for name, sl in {
 'halo': (slice(10,140), slice(800,870)),
 'side': (slice(10,140), slice(560,720)),
 'bot halo': (slice(960,1070), slice(800,870)),
}.items():
    print(name, 'corr static/p', round(corr(hp(static)[sl], hp(p)[sl]),3), 'glow hp', round(float(hp(glow)[sl].std()),2), 'static hp', round(float(hp(static)[sl].std()),2))
