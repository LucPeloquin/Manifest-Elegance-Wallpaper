
import numpy as np, cv2
p=cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
g=np.load('/workspace/manifest/v12/glow_hp.npy')
gm=np.abs(g).mean(2)
# sample frames
idxs=list(range(0,240,4))
frames=[]
for i in idxs:
    frames.append(cv2.imread(f'/workspace/manifest/v12/seq/f{i:03d}.png').astype(np.float32))
stack=np.stack(frames,0)
tvar=stack.std(0).mean(2)
f0=cv2.imread('/workspace/manifest/v12/seq/f000.png').astype(np.float32)
print('f0 vs v10 max', float(np.abs(f0-p).max()), 'mean', float(np.abs(f0-p).mean()))
print('f0 vs v10 beam top max', float(np.abs(f0-p)[0:150,760:1136].max()), 'mean', float(np.abs(f0-p)[0:150,760:1136].mean()))
print('f0 vs v10 beam bot max', float(np.abs(f0-p)[912:1080,760:1136].max()))

# dark low-glow pixels: luminance low and glow small
lum=p.mean(2)
def region_stats(name, y0,y1,x0,x1):
    sub_t=tvar[y0:y1,x0:x1]
    sub_g=gm[y0:y1,x0:x1]
    sub_l=lum[y0:y1,x0:x1]
    dark=(sub_l<70)&(sub_g<2.0)
    if dark.sum()<10:
        print(name,'few dark', int(dark.sum()))
        return
    print(name, 'dark px', int(dark.sum()), 'tvar mean', round(float(sub_t[dark].mean()),3), 'tvar p95', round(float(np.percentile(sub_t[dark],95)),3), 'tvar max', round(float(sub_t.max()),3),
          'all tvar mean', round(float(sub_t.mean()),3))

region_stats('top L beside', 0,145, 680, 860)
region_stats('top R beside', 0,145, 1040, 1240)
region_stats('bot L beside', 930,1080, 680, 860)
region_stats('bot R beside', 930,1080, 1040, 1240)
region_stats('far left', 0,145, 200, 500)
region_stats('beam core top', 0,145, 880, 1020)
region_stats('outside anim', 200,850, 0, 700)

# max temporal change of dark pixels inside glow support but low glow
for name,(y0,y1,x0,x1) in {
 'top support L':(0,145,760,880),
 'top support R':(0,145,1020,1135),
 'bot support L':(920,1080,760,880),
 'bot support R':(920,1080,1020,1135),
}.items():
    dark=(lum[y0:y1,x0:x1]<65)&(gm[y0:y1,x0:x1]<3)
    tt=tvar[y0:y1,x0:x1]
    print(name,'n',int(dark.sum()),'tvar mean', round(float(tt[dark].mean()),3) if dark.any() else None, 'p99', round(float(np.percentile(tt[dark],99)),3) if dark.any() else None)

# compare f0 and extreme frame dark pixels difference
# find frame with largest beam change
best=0; bestv=-1
for k,i in enumerate(idxs):
    v=float(np.abs(frames[k]-p)[0:140,820:1100].mean())
    if v>bestv:
        bestv=v; best=i
print('largest top change frame', best, bestv)
ext=cv2.imread(f'/workspace/manifest/v12/seq/f{best:03d}.png').astype(np.float32)
diff=np.abs(ext-f0).mean(2)
for name,(y0,y1,x0,x1) in {
 'top L dark':(0,140,760,850),
 'top R dark':(0,140,1060,1135),
 'bot L dark':(940,1080,760,860),
 'bot R dark':(940,1080,1050,1135),
}.items():
    dark=(lum[y0:y1,x0:x1]<60)
    print(name,'dark diff mean', round(float(diff[y0:y1,x0:x1][dark].mean()),3) if dark.any() else None,
          'max', round(float(diff[y0:y1,x0:x1][dark].max()),3) if dark.any() else None,
          'n', int(dark.sum()))

cv2.imwrite('/workspace/manifest/v13/v12_tvar.png', np.clip(tvar*8,0,255).astype(np.uint8))
