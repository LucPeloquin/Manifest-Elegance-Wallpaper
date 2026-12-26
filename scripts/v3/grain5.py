import numpy as np,cv2
from common import *
M,B=load()
H,W=M.shape[:2]
low=cv2.GaussianBlur(M,(0,0),2.5)
hp=M-low
mask=np.load('mask_d4.npy')
fill=cv2.imread('bgh_d4_low.png').astype(np.float32)
dial=np.zeros((H,W),bool); dial[424:552,878:1030]=True; dial[552:616,912:1004]=True
valid=(~mask)&dial
# exemplar: for each mask pixel, search candidate offsets, pick offset where source valid and local neighborhood matches? 
# Simpler coherent: use patch-based: divide mask into blocks, for each block find offset minimizing SSD on overlap with already known pixels.

def zoom(img,fn):
    cv2.imwrite(fn,cv2.resize(np.clip(img[420:630,890:1050],0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))
def zoomhp(img,fn):
    L=img.mean(2); h=L-cv2.GaussianBlur(L,(0,0),2.5)
    cv2.imwrite(fn,cv2.resize(np.clip(128+h[420:630,890:1050]*5,0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST))

# Build grain field by copying from source with offsets chosen per connected component? 
# Use cv2 inpaint on hp? blur.

# Frequency synthesis: match power spectrum of valid hp.
ys,xs=np.nonzero(valid)
# take patches
patch=hp[560:612,915:1000]
print('patch', patch.shape, patch.std(0))

rng=np.random.default_rng(1)
# generate noise, filter to match spectrum
# estimate spectrum from several patches via autocorrelation
ref=[]
for (y0,x0,h,w) in [(560,915,50,85),(470,880,70,50),(430,985,40,40),(575,915,35,80)]:
    p=hp[y0:y0+h,x0:x0+w]
    ref.append(p)

# Use random donor but blur slightly? 

# Coherent copy: for each pixel choose offset based on position modulo
# Let's implement patch quilting on hp.
known = valid.copy()
grain = hp.copy()
# work region
ys,xs=np.nonzero(mask)
y0,y1=ys.min()-1,ys.max()+2; x0,x1=xs.min()-1,xs.max()+2
PS=9
# candidate source patches: centers where patch fully valid
cands=[]
for cy in range(y0-70,y1+70):
    for cx in range(x0-70,x1+70):
        if cy-PS<0 or cx-PS<0 or cy+PS>=H or cx+PS>=W: continue
        if valid[cy-PS:cy+PS+1, cx-PS:cx+PS+1].all():
            lp=low[cy-PS:cy+PS+1, cx-PS:cx+PS+1].mean(2)
            gx=cv2.Sobel(lp,cv2.CV_32F,1,0); gy=cv2.Sobel(lp,cv2.CV_32F,0,1)
            if np.percentile(np.hypot(gx,gy),95) < 12:
                cands.append((cy,cx))
cands=np.array(cands)
print('cands',len(cands))
src_p=np.stack([hp[cy-PS:cy+PS+1, cx-PS:cx+PS+1] for cy,cx in cands])  # N,2PS+1,2PS+1,3

# order: from boundary inward
dist=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)
order=[]
step=5
centers=[]
for cy in range(y0,y1,step):
    for cx in range(x0,x1,step):
        if mask[max(0,cy-PS):cy+PS+1, max(0,cx-PS):cx+PS+1].any():
            centers.append((dist[cy,cx],cy,cx))
centers.sort()
filled_count=0
for _,cy,cx in centers:
    py0,py1=cy-PS,cy+PS+1; px0,px1=cx-PS,cx+PS+1
    if py0<0 or px0<0 or py1>H or px1>W: continue
    tgt_mask=mask[py0:py1,px0:px1]
    if not tgt_mask.any(): continue
    known_p=known[py0:py1,px0:px1]
    if known_p.sum()<5: continue
    tgt=grain[py0:py1,px0:px1]
    diff=((src_p-tgt[None])**2).sum(3)
    w=known_p[None].astype(np.float32)
    err=(diff*w).sum((1,2))/max(known_p.sum(),1)
    # small random among best
    k=np.argmin(err)
    best=src_p[k]
    # paste only unknown mask pixels, with? just copy
    put=tgt_mask & (~known[py0:py1,px0:px1])
    g=grain[py0:py1,px0:px1]
    g[put]=best[put]
    kn=known[py0:py1,px0:px1]
    kn[put]=True
    filled_count+=put.sum()
print('filled',filled_count,'remain', (mask & ~known).sum())
# remaining: random
rem=mask & ~known
if rem.any():
    vy,vx=np.nonzero(valid)
    sel=rng.integers(0,len(vy),rem.sum())
    grain[rem]=hp[vy[sel],vx[sel]]
out=fill+grain
out[~mask]=M[~mask]
zoom(out,'z_grainQ2.png'); zoomhp(out,'z_grainQ2_hp.png')
cv2.imwrite('bg_grainQ2.png',np.clip(out,0,255).astype(np.uint8))
print('std', grain[mask].std(0), hp[valid].std(0))
