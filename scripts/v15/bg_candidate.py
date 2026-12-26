
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
H,W = p.shape[:2]
low = cv2.GaussianBlur(p,(0,0),3.0)
B,G,R = low[:,:,0], low[:,:,1], low[:,:,2]
chroma = np.maximum.reduce([R,G,B]) - np.minimum.reduce([R,G,B])

def fill_low(y0, y1, thr, search_l, search_r):
    bg = low.copy()
    bounds=[]
    for y in range(y0,y1):
        row = chroma[y]
        # left boundary: first x from left where chroma exceeds thr, within search
        xl = None
        for x in range(search_l, search_r):
            if row[x] > thr and row[min(x+3,W-1)] > thr:
                xl = x
                break
        xr = None
        for x in range(search_r, search_l, -1):
            if row[x] > thr and row[max(x-3,0)] > thr:
                xr = x
                break
        if xl is None or xr is None or xr-xl < 10:
            bounds.append((y,None,None))
            continue
        # step outward a little so boundary is outside flame
        xl2 = max(xl-2, 0)
        xr2 = min(xr+2, W-1)
        L = low[y, xl2-6:xl2].mean(0)
        Rgt = low[y, xr2+1:xr2+7].mean(0)
        n = xr2-xl2+1
        t = np.linspace(0,1,n,dtype=np.float32)[:,None]
        # smoothstep interpolation
        ts = t*t*(3-2*t)
        bg[y, xl2:xr2+1] = L*(1-ts) + Rgt*ts
        bounds.append((y,xl2,xr2))
    return bg, bounds

bg_low, bt = fill_low(0, 150, 6.0, 740, 1180)
bg_low, bb = fill_low(918, H, 6.0, 740, 1180) if False else (bg_low, None)
# redo bottom on bg_low
def fill_bottom(bg, thr):
    bounds=[]
    for y in range(918, H):
        row = chroma[y]
        xl=xr=None
        for x in range(740, 1180):
            if row[x] > thr and row[x+3] > thr:
                xl=x; break
        for x in range(1180, 740, -1):
            if row[x] > thr and row[x-3] > thr:
                xr=x; break
        if xl is None or xr is None or xr-xl<10:
            bounds.append((y,None,None)); continue
        xl2=max(xl-2,0); xr2=min(xr+2,W-1)
        L = low[y, xl2-6:xl2].mean(0)
        Rgt = low[y, xr2+1:xr2+7].mean(0)
        n=xr2-xl2+1
        t=np.linspace(0,1,n,dtype=np.float32)[:,None]
        ts=t*t*(3-2*t)
        bg[y, xl2:xr2+1] = L*(1-ts)+Rgt*ts
        bounds.append((y,xl2,xr2))
    return bounds
bb = fill_bottom(bg_low, 8.0)
print('top bounds', bt[::15])
print('bot bounds', bb[::12])

# grain: original high frequency
grain = p - cv2.GaussianBlur(p,(0,0),3.0)
# background candidate without new grain: low fill + original grain (grain suppressed under flame)
cand = bg_low + grain
cv2.imwrite('/workspace/manifest/v15/cand_bg_origgrain.png', np.clip(cand,0,255).astype(np.uint8))
cv2.imwrite('/workspace/manifest/v15/cand_bglow.png', np.clip(bg_low,0,255).astype(np.uint8))
np.save('/workspace/manifest/v15/bg_low_cand.npy', bg_low)
np.save('/workspace/manifest/v15/bounds_top.npy', np.array([(a if a is not None else -1, b if b is not None else -1) for _,a,b in bt]))
