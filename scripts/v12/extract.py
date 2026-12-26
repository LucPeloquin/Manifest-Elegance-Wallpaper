import numpy as np, cv2

p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
H, W = p.shape[:2]

def hinterp(img, y0, y1, xl, xr, aw=8):
    out = img.copy()
    for y in range(y0, y1):
        L = img[y, xl-aw:xl].mean(0)
        R = img[y, xr:xr+aw].mean(0)
        t = np.linspace(0, 1, xr-xl, dtype=np.float32)[:, None]
        out[y, xl:xr] = L*(1-t) + R*t
    return out

# Smooth illumination
low = cv2.GaussianBlur(p, (0, 0), 2.4)
bg_low = hinterp(low, 0, 156, 770, 1145, 10)
bg_low = hinterp(bg_low, 908, H, 770, 1145, 10)

smooth = low - bg_low

hp = p - low
kx = cv2.getGaussianKernel(3, 0.7)
ky = cv2.getGaussianKernel(41, 8.0)
coh = cv2.sepFilter2D(hp, -1, kx, ky)

# Beam weight from smooth glow magnitude, so coherent background streaks stay out
mag = np.clip(smooth, 0, None).mean(2)
# also allow negative? glow is mostly positive
w = np.clip((mag - 3.0) / 10.0, 0, 1)
w = cv2.GaussianBlur(w, (0, 0), 1.2)

glow = smooth + coh * w[:, :, None]

# limit to vertical beam boxes
m = np.zeros((H, W), np.float32)
m[0:152, 748:1172] = 1
m[912:H, 748:1172] = 1
m = cv2.GaussianBlur(m, (0, 0), 1.5)
m[152:912] = 0
glow *= m[:, :, None]

np.save('/workspace/manifest/v12/glow.npy', glow)
static = p - glow
np.save('/workspace/manifest/v12/static.npy', static)
cv2.imwrite('/workspace/manifest/v12/static_top.png', cv2.resize(np.clip(static[0:170,680:1240],0,255).astype(np.uint8), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v12/static_bot.png', cv2.resize(np.clip(static[900:1080,680:1240],0,255).astype(np.uint8), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v12/glow_top.png', cv2.resize(np.clip(glow[0:170,680:1240]*1.4+20,0,255).astype(np.uint8), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v12/glow_bot.png', cv2.resize(np.clip(glow[900:1080,680:1240]*1.4+20,0,255).astype(np.uint8), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v12/weight_top.png', cv2.resize((w[0:170,680:1240]*255).astype(np.uint8), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST))

def hpstd(a, sl):
    h = a - cv2.GaussianBlur(a, (0,0), 1.4)
    return float(h[sl].std())

print('glow min max', float(glow.min()), float(glow.max()))
print('recon', float(np.abs(static + glow - p).max()))
for label, sl in {
 'top halo L': (slice(10,140), slice(790,870)),
 'top core': (slice(10,140), slice(910,1030)),
 'side': (slice(10,140), slice(560,720)),
 'bot halo L': (slice(940,1070), slice(790,870)),
}.items():
    print(label, 'static hp', round(hpstd(static, sl),2), 'p hp', round(hpstd(p, sl),2), 'glow hp', round(hpstd(glow, sl),2))

# correlation of static highpass with original highpass in halo: should be high if grain preserved
def corr(u, v):
    u = u.ravel()-u.mean(); v=v.ravel()-v.mean()
    den = np.sqrt((u*u).sum()*(v*v).sum())
    return float((u*v).sum()/den) if den else 0
hp_p = p - cv2.GaussianBlur(p,(0,0),1.4)
hp_s = static - cv2.GaussianBlur(static,(0,0),1.4)
hp_g = glow - cv2.GaussianBlur(glow,(0,0),1.4)
for label, sl in {
 'top halo L': (slice(10,140), slice(790,870)),
 'top halo R': (slice(10,140), slice(1040,1130)),
 'bot halo L': (slice(940,1070), slice(800,880)),
 'side': (slice(10,140), slice(560,720)),
}.items():
    print(label, 'corr static/p', round(corr(hp_s[sl], hp_p[sl]),3), 'corr glow/p', round(corr(hp_g[sl], hp_p[sl]),3))
