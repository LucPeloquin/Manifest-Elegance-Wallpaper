
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
H,W = p.shape[:2]
bg_low = np.load('/workspace/manifest/v15/bg_low_cand.npy')
filled = np.load('/workspace/manifest/v15/filled_mask.npy').copy()
low = cv2.GaussianBlur(p,(0,0),3.0)
grain = p - low
filled[:, :750] = False
filled[:, 1136:] = False

LEFT = (665, 800)
RIGHT = (1204, 1248)
RIGHT = (1204, 1248)

def sample_reflect(interval, dist):
    a,b = interval
    span = b-a
    m = dist % (2*span)
    if m < span:
        return a + m
    else:
        return b - (m - span)

synth = np.zeros_like(grain)
lum_bg = bg_low.mean(2)
for y in range(H):
    xs = np.where(filled[y])[0]
    if len(xs)==0: continue
    xl, xr = int(xs.min()), int(xs.max())
    src_lum = 0.5*(lum_bg[y, LEFT[0]:LEFT[1]].mean() + lum_bg[y, RIGHT[0]:RIGHT[1]].mean())
    for x in range(xl, xr+1):
        sl = sample_reflect(LEFT, x-xl)
        sr = sample_reflect(RIGHT, xr-x)
        wl = 1.0 - (x-xl)/max(xr-xl,1)
        wr = 1.0-wl
        w = np.array([max(wl,0), max(wr,0)], np.float32)
        if w.sum()==0: w[:]=1
        w /= w.sum()
        v = w[0]*grain[y, sl] + w[1]*grain[y, sr]
        comp = 1.0/np.sqrt(np.sum(w*w))
        ratio = float(np.clip(lum_bg[y, x] / max(src_lum,1), 0.35, 1.25))
        synth[y,x] = v*comp*ratio

bg_final = p.copy()
bg_final[filled] = (bg_low + synth)[filled]
np.save('/workspace/manifest/v15/bg_clean.npy', bg_final)
np.save('/workspace/manifest/v15/filled_mask.npy', filled)
cv2.imwrite('/workspace/manifest/v15/background_plate_clean.png', np.clip(np.rint(bg_final),0,255).astype(np.uint8))

g=bg_final.mean(2)
hp=g-cv2.GaussianBlur(g,(0,0),2)
v=np.clip(hp*3+128,0,255).astype(np.uint8)
cv2.imwrite('/workspace/manifest/v15/try4_hp_top.png', cv2.resize(v[0:165,640:1300],None,fx=1.6,fy=1.6,interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v15/try4_hp_bot.png', cv2.resize(v[890:1080,640:1300],None,fx=1.6,fy=1.6,interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v15/try4_top.png', cv2.resize(np.clip(bg_final[0:180,640:1300],0,255).astype(np.uint8),None,fx=1.5,fy=1.5,interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v15/try4_bot.png', cv2.resize(np.clip(bg_final[880:1080,640:1300]*2.0,0,255).astype(np.uint8),None,fx=1.5,fy=1.5,interpolation=cv2.INTER_NEAREST))
# compare decorations
d=np.abs(bg_final-p).mean(2)
print('dash region max diff', float(d[28:46,1136:1200].max()), 'vline', float(d[0:160,1254:1266].max()))
print('outside filled max diff', float(d[~filled].max()))
for name,(y0,y1) in {'top':(0,145),'bot':(930,1075)}.items():
    e=hp[y0:y1].std(0)
    print(name,[round(float(e[x]),2) for x in range(680,1220,20)])
