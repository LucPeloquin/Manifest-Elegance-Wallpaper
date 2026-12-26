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

hp = p - low
kx = np.array([1.0], np.float32)
ky = cv2.getGaussianKernel(25, 5).astype(np.float32)
coh_hp = cv2.sepFilter2D(hp, -1, kx, ky)

k = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1))
th = cv2.morphologyEx(p, cv2.MORPH_TOPHAT, k)
coh_th = cv2.sepFilter2D(th, -1, kx, cv2.getGaussianKernel(31, 6).astype(np.float32))

mag = np.clip(smooth, 0, None).mean(2)
w = np.clip((mag - 2.0) / 8.0, 0, 1)
w = cv2.GaussianBlur(w, (0, 0), 1.0)

m = np.zeros((H, W), np.float32)
m[0:152, 750:1138] = 1
m[912:H, 750:1138] = 1
m = cv2.GaussianBlur(m, (0, 0), 1.5)
m[152:912] = 0
m[:, 1136:] = 0

def build(detail, name):
    glow = (smooth + detail * w[:, :, None]) * m[:, :, None]
    static = p - glow
    bgm = cv2.medianBlur(np.clip(static, 0, 255).astype(np.uint8), 21).astype(np.float32)
    dev = static - bgm
    cv2.imwrite(f'/workspace/manifest/v12/dev_{name}_top.png', cv2.resize(np.clip(dev[0:160,780:1140]*4+128,0,255).astype(np.uint8), None, fx=1.8, fy=1.8, interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(f'/workspace/manifest/v12/dev_{name}_bot.png', cv2.resize(np.clip(dev[920:1080,780:1140]*4+128,0,255).astype(np.uint8), None, fx=1.8, fy=1.8, interpolation=cv2.INTER_NEAREST))
    peaks = []
    for y,x in [(60,996),(100,1000),(130,997)]:
        peaks.append(round(float(static[y,x].mean()),1))
    print(name, 'static filament', peaks, 'glow hp halo', round(float((glow-cv2.GaussianBlur(glow,(0,0),1.3))[10:140,800:870].std()),2))
    np.save(f'/workspace/manifest/v12/glow_{name}.npy', glow)

build(coh_hp, 'hp')
for a in [0.35, 0.5, 0.65]:
    build(coh_hp*(1-a) + coh_th*a, f'a{a}')
build(coh_th*0.55, 'th55')
