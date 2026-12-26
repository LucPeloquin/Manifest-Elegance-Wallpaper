
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
H,W = p.shape[:2]
bg_low = np.load('/workspace/manifest/v15/bg_low_cand.npy')
filled = np.load('/workspace/manifest/v15/filled_mask.npy').copy()
low = cv2.GaussianBlur(p,(0,0),3.0)
grain = p - low

# do not treat background decorations as filled: restrict filled to central columns
filled[:, :760] = False
filled[:, 1145:] = False
# restore any decoration rows? check row 40
for y in [36,40]:
    xs=np.where(filled[y])[0]
    print('filled',y, (int(xs.min()), int(xs.max())) if len(xs) else None)

# safe source intervals
LEFT = (670, 790)
RIGHT = (1135, 1245)

def sample_reflect(interval, dist):
    a,b = interval
    span = b-a
    m = dist % (2*span)
    if m < span:
        return a + m
    else:
        return b - (m - span)

synth = np.zeros_like(grain)
for y in range(H):
    xs = np.where(filled[y])[0]
    if len(xs)==0: continue
    xl, xr = int(xs.min()), int(xs.max())
    for x in range(xl, xr+1):
        sl = sample_reflect(LEFT, x-xl)
        sr = sample_reflect(RIGHT, xr-x)
        wl = 1.0 - (x-xl)/max(xr-xl,1)
        wr = 1.0-wl
        w = np.array([wl, wr], np.float32)
        w = np.maximum(w, 0)
        if w.sum()==0: w[:]=1
        w /= w.sum()
        v = w[0]*grain[y, sl] + w[1]*grain[y, sr]
        comp = 1.0/np.sqrt(np.sum(w*w))
        synth[y,x] = v*comp

# brightness scaling: grain amplitude scales with local background brightness
# source brightness
srcL = float(bg_low[:, LEFT[0]:LEFT[1]].mean())
# scale per pixel by bg_low / source local brightness
# compute source brightness per row
bg = bg_low + synth
# scale synth by ratio of local bg_low luminance to source luminance, gently
lum_bg = bg_low.mean(2)
for y in range(H):
    xs=np.where(filled[y])[0]
    if len(xs)==0: continue
    src_lum = 0.5*(lum_bg[y, LEFT[0]:LEFT[1]].mean() + lum_bg[y, RIGHT[0]:RIGHT[1]].mean())
    if src_lum < 1: continue
    for x in xs:
        ratio = lum_bg[y, x] / src_lum
        ratio = float(np.clip(ratio, 0.35, 1.25))
        synth[y,x] *= ratio

bg = bg_low + synth
bg_final = p.copy()
bg_final[filled] = bg[filled]
np.save('/workspace/manifest/v15/bg_clean.npy', bg_final)
np.save('/workspace/manifest/v15/filled_mask.npy', filled)
cv2.imwrite('/workspace/manifest/v15/bg_clean_try3.png', np.clip(bg_final,0,255).astype(np.uint8))

g=bg_final.mean(2)
hp=g-cv2.GaussianBlur(g,(0,0),2)
for name,(y0,y1) in {'top':(0,145),'bot':(925,1075)}.items():
    e=hp[y0:y1].std(0)
    print(name,[round(float(e[x]),2) for x in range(680,1240,20)])
v=np.clip(hp*3+128,0,255).astype(np.uint8)
cv2.imwrite('/workspace/manifest/v15/try3_hp_top.png', cv2.resize(v[0:160,640:1300],None,fx=1.6,fy=1.6,interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v15/try3_hp_bot.png', cv2.resize(v[900:1080,640:1300],None,fx=1.6,fy=1.6,interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v15/try3_top.png', cv2.resize(np.clip(bg_final[0:175,640:1300],0,255).astype(np.uint8),None,fx=1.5,fy=1.5,interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v15/try3_bot.png', cv2.resize(np.clip(bg_final[880:1080,640:1300]*2.0,0,255).astype(np.uint8),None,fx=1.5,fy=1.5,interpolation=cv2.INTER_NEAREST))
print('ok')
