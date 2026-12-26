
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
H,W = p.shape[:2]
bg_low = np.load('/workspace/manifest/v15/bg_low_cand.npy')
low = cv2.GaussianBlur(p,(0,0),3.0)
grain = p - low

# rebuild fill masks from difference between bg_low and low
diff = np.abs(bg_low - low).mean(2)
filled = diff > 0.15
# expand a bit to include boundary
filled_u8 = filled.astype(np.uint8)*255
filled_u8 = cv2.dilate(filled_u8, np.ones((3,7),np.uint8))
filled = filled_u8>0
# limit to flame bands
band = np.zeros((H,W),bool)
band[:152]=True
band[916:]=True
filled &= band
print('filled px', int(filled.sum()))

# synthesize grain by mirroring from outside the filled span, per row
synth = grain.copy()
rng = np.random.default_rng(7)
for y in range(H):
    xs = np.where(filled[y])[0]
    if len(xs)==0: continue
    xl, xr = xs.min(), xs.max()
    # source grain rows: same row
    for x in range(xl, xr+1):
        # mirror across left edge and right edge
        xl_src = xl - 1 - (x - xl)
        xr_src = xr + 1 + (xr - x)
        # if source falls inside filled or out of image, fall back
        wl = 1.0 - (x-xl)/max(xr-xl,1)
        wr = 1.0 - wl
        vals=[]
        wts=[]
        if 0 <= xl_src < W and not filled[y, xl_src]:
            vals.append(grain[y, xl_src]); wts.append(wl+0.05)
        if 0 <= xr_src < W and not filled[y, xr_src]:
            vals.append(grain[y, xr_src]); wts.append(wr+0.05)
        if not vals:
            # search outward
            for d in range(1,80):
                if xl-d>=0 and not filled[y, xl-d]:
                    vals.append(grain[y, xl-d]); wts.append(1); break
        if vals:
            wts=np.array(wts,np.float32); wts/=wts.sum()
            synth[y,x] = sum(w*v for w,v in zip(wts,vals))

# scale synth grain by local background brightness relative to source brightness
# estimate source grain amplitude vs background brightness
bg = bg_low + synth
# outside filled, use original pixels exactly
bg_final = p.copy()
bg_final[filled] = bg[filled]

np.save('/workspace/manifest/v15/bg_filled_try.npy', bg_final)
np.save('/workspace/manifest/v15/filled_mask.npy', filled)
cv2.imwrite('/workspace/manifest/v15/bg_filled_try.png', np.clip(bg_final,0,255).astype(np.uint8))

def showcrop(img, name, boost=1.0):
    a=np.clip(img*boost,0,255).astype(np.uint8)
    top=cv2.resize(a[0:175,680:1240],None,fx=1.6,fy=1.6,interpolation=cv2.INTER_NEAREST)
    bot=cv2.resize(a[890:1080,680:1240],None,fx=1.6,fy=1.6,interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(f'/workspace/manifest/v15/{name}_top.png', top)
    cv2.imwrite(f'/workspace/manifest/v15/{name}_bot.png', bot)
showcrop(bg_final,'trybg')
showcrop(bg_final,'trybgb',2.0)
g=bg_final.mean(2)
hp=g-cv2.GaussianBlur(g,(0,0),3)
v=np.clip(hp*3+128,0,255).astype(np.uint8)
showcrop(cv2.cvtColor(v,cv2.COLOR_GRAY2BGR),'trybghp')
print('done')
