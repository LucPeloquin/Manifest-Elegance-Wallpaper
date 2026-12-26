
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
H,W = p.shape[:2]
bg_low = np.load('/workspace/manifest/v15/bg_low_cand.npy')
filled = np.load('/workspace/manifest/v15/filled_mask.npy')
low = cv2.GaussianBlur(p,(0,0),3.0)
grain = p - low

synth = grain.copy()
for y in range(H):
    xs = np.where(filled[y])[0]
    if len(xs)==0: continue
    xl, xr = int(xs.min()), int(xs.max())
    # available clean source widths
    left_avail = xl  # 0..xl-1
    right_avail = W-1-xr
    for x in range(xl, xr+1):
        # reflect left source repeatedly
        def reflect_left(x):
            # distance into hole
            d = x - xl  # 0.. 
            period = max(xl-2, 1)
            # triangle wave reflection within [1, xl-1]
            span = xl - 1
            if span < 4:
                return None
            m = d % (2*span)
            if m < span:
                src = xl - 1 - m
            else:
                src = 1 + (m - span)
            return src
        def reflect_right(x):
            d = xr - x
            span = (W-1) - (xr+1)
            if span < 4:
                return None
            m = d % (2*span)
            if m < span:
                src = xr + 1 + m
            else:
                src = (W-2) - (m - span)
            return src
        sl = reflect_left(x)
        sr = reflect_right(x)
        wl = 1.0 - (x-xl)/max(xr-xl,1)
        wr = 1.0 - wl
        vals=[]; wts=[]
        if sl is not None and not filled[y, sl]:
            vals.append(grain[y, sl]); wts.append(wl)
        if sr is not None and not filled[y, sr]:
            vals.append(grain[y, sr]); wts.append(wr)
        if not vals:
            synth[y,x]=0
            continue
        wts=np.array(wts,np.float32)
        # avoid zero weights
        wts=np.maximum(wts, 0.0)
        if wts.sum()==0:
            wts[:]=1
        wts/=wts.sum()
        v=sum(w*val for w,val in zip(wts,vals))
        # variance compensation assuming independent equal variance
        comp = 1.0/np.sqrt(np.sum(wts**2))
        synth[y,x]=v*comp

bg = bg_low + synth
bg_final = p.copy()
bg_final[filled] = bg[filled]
np.save('/workspace/manifest/v15/bg_filled_try2.npy', bg_final)
cv2.imwrite('/workspace/manifest/v15/bg_filled_try2.png', np.clip(bg_final,0,255).astype(np.uint8))
g=bg_final.mean(2)
hp=g-cv2.GaussianBlur(g,(0,0),2)
for name,(y0,y1) in {'top':(0,145),'bot':(925,1075)}.items():
    e=np.abs(hp[y0:y1]).mean(0)
    print(name,[round(float(e[x]),2) for x in range(760,1160,16)])
v=np.clip(hp*3+128,0,255).astype(np.uint8)
cv2.imwrite('/workspace/manifest/v15/try2_hp_top.png', cv2.resize(v[0:160,700:1220],None,fx=1.8,fy=1.8,interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v15/try2_hp_bot.png', cv2.resize(v[900:1080,700:1220],None,fx=1.8,fy=1.8,interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v15/try2_top.png', cv2.resize(np.clip(bg_final[0:170,680:1240],0,255).astype(np.uint8),None,fx=1.6,fy=1.6,interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v15/try2_bot.png', cv2.resize(np.clip(bg_final[890:1080,680:1240]*2.0,0,255).astype(np.uint8),None,fx=1.6,fy=1.6,interpolation=cv2.INTER_NEAREST))
print('saved')
