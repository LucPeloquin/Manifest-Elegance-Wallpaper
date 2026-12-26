import numpy as np, cv2
V='/workspace/manifest/v14'
glow=np.load(f'{V}/glow.npy').astype(np.float32)
static=np.load(f'{V}/static.npy').astype(np.float32)
p=cv2.imread('/workspace/manifest/v10/preview_0440.png')
pg=cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(np.float32)
gm=np.abs(glow).max(2)
H,W=pg.shape
yy,xx=np.mgrid[0:H,0:W]
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
TOP_ATTACH=148.0; BOT_ATTACH=916.0
d_top=np.clip((TOP_ATTACH-ys)/TOP_ATTACH,0,1)
d_bot=np.clip((ys-BOT_ATTACH)/(H-1-BOT_ATTACH),0,1)
d=np.where(ys<540,d_top,d_bot).astype(np.float32)
env0=d*d*(3-2*d)
col=np.clip((xs-700)/30,0,1)*np.clip((1220-xs)/30,0,1)
vert=((ys<TOP_ATTACH)|(ys>BOT_ATTACH)).astype(np.float32)
env=(env0*col*vert).astype(np.float32)

def raw_out(i):
    dx=(env*55.0*np.sin(2*np.pi*i/240)).astype(np.float32)
    moved=cv2.remap(glow,(xs-dx).astype(np.float32),ys,interpolation=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return static+moved, dx

print('CLIPPING (float composite before rounding), compared with frame 0')
for i in [0,60,120,180]:
    out,dx=raw_out(i)
    lo=(out< -0.5); hi=(out>255.5)
    saved=cv2.imread(f'{V}/seq/f{i:03d}.png').astype(np.int16)
    clipped_saved=((saved==0)&(out< -0.5)) | ((saved==255)&(out>255.5))
    f0=cv2.imread(f'{V}/seq/f000.png').astype(np.int16)
    base_lo=((f0==0)&(p.astype(np.int16)==0))
    print(f'frame {i}: below 0 samples {int(lo.sum())}, above 255 samples {int(hi.sum())}, min {out.min():.2f}, max {out.max():.2f}')
    for name,m in [('lo',lo.any(2)),('hi',hi.any(2))]:
        if m.any():
            y_,x_=np.where(m)
            print(f'   {name} bbox y {y_.min()}-{y_.max()} x {x_.min()}-{x_.max()}')
    # newly clipped relative to frame 0
    s0=cv2.imread(f'{V}/seq/f000.png')
    newlo=(saved==0)&(s0>3)
    newhi=(saved==255)&(s0<252)
    print(f'   saved pixels newly at 0 where frame0 >3: {int(newlo.any(2).sum())}; newly at 255 where frame0 <252: {int(newhi.any(2).sum())}')

# support-edge check: does the hard glow boundary at x=760 / x=1135 become visible or get squashed by the column fade?
print()
print('GLOW SUPPORT EDGES')
for i in [60,180]:
    out,dx=raw_out(i)
    s=np.sin(2*np.pi*i/240)
    for name,rows,tiprows in [('top',(0,148),(0,10)),('bottom',(916,1080),(1070,1080))]:
        e=float(env0[tiprows[0]:tiprows[1]].mean())
        shift=55*s*e
        print(f'frame {i} {name}: tip shift {shift:+.1f}px, support edges would land at {760+shift:.1f} and {1135+shift:.1f}')

# background stability
src=np.stack([cv2.imread(f'{V}/seq/f{i:03d}.png', cv2.IMREAD_GRAYSCALE).astype(np.float32) for i in range(240)])
tvar=src.std(0); rng=src.max(0)-src.min(0)
band=(yy<150)|(yy>920)
darklow=band&(pg<62)&(gm<1.5)
outside=band&((xx<740)|(xx>1150))&(pg<80)
far=(yy>220)&(yy<860)
def report(name,mask,t=tvar,r=rng):
    print(name,'n',int(mask.sum()),'tvar mean',round(float(t[mask].mean()),4),'p95',round(float(np.percentile(t[mask],95)),3),'max',round(float(t[mask].max()),3),
          'range mean',round(float(r[mask].mean()),3),'range p95',round(float(np.percentile(r[mask],95)),3),'range max',round(float(r[mask].max()),3))
print()
print('BACKGROUND STABILITY, source PNG frames')
report('dark low-glow beside beams', darklow)
report('dark low-glow top L', darklow&(yy<150)&(xx<880))
report('dark low-glow top R', darklow&(yy<150)&(xx>1030))
report('dark low-glow bot L', darklow&(yy>920)&(xx<880))
report('dark low-glow bot R', darklow&(yy>920)&(xx>1030))
report('outside glow support', outside)
report('watch/center', far)
def hp(a): return a-cv2.GaussianBlur(a,(0,0),1.3)
h0=hp(src[0])
for i in [30,60,90,120,150,180,210,239]:
    hi=hp(src[i]); a=h0[darklow]-h0[darklow].mean(); b=hi[darklow]-hi[darklow].mean()
    corr=float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
    print('src frame',i,'dark hp corr vs f0',round(corr,5),'mad',round(float(np.abs(src[i][darklow]-src[0][darklow]).mean()),4),'max',int(np.abs(src[i][darklow]-src[0][darklow]).max()))

# regions that must stay still
still=np.ones((H,W),bool)
still[0:150,690:1230]=False
still[915:1080,690:1230]=False
mx=0; cnt=0
for i in range(240):
    dd=np.abs(src[i]-src[0])
    mx=max(mx,float(dd[still].max())); cnt+=int((dd[still]>0).sum())
print('outside top/bottom beam columns (incl. diagonals, watch, hands, glass): max change vs f0', mx, 'changed samples', cnt)
hands=(yy>380)&(yy<700)&(xx>860)&(xx<1060)
print('watch face/hands box max temporal range', float(rng[hands].max()))

# seam
steps=[float(np.abs(src[i+1]-src[i]).mean()) for i in range(239)]
print('source seam f239->f0 mean', round(float(np.abs(src[0]-src[239]).mean()),4), 'median step', round(float(np.median(steps)),4), 'max step', round(max(steps),4))

# decoded
cap=cv2.VideoCapture(f'{V}/manifest_wisps_loop.mp4')
dec=[]
while True:
    ok,fr=cap.read()
    if not ok: break
    dec.append(cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY).astype(np.float32))
dec=np.stack(dec)
print()
print('DECODED MP4 frames', dec.shape)
report('decoded dark low-glow', darklow, dec.std(0), dec.max(0)-dec.min(0))
err=np.abs(dec-src)
print('decode error darklow mean', round(float(err[:,darklow].mean()),3), 'full mean', round(float(err.mean()),3))
h0=hp(dec[0])
for i in [60,120,180]:
    hi=hp(dec[i]); a=h0[darklow]-h0[darklow].mean(); b=hi[darklow]-hi[darklow].mean()
    print('decoded frame',i,'dark hp corr',round(float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())),5),'mad',round(float(np.abs(dec[i][darklow]-dec[0][darklow]).mean()),4))
d0=np.abs(dec[0]-pg)
print('decoded frame0 vs v10 gray mean', round(float(d0.mean()),3), 'max', int(d0.max()))
print('decoded seam mean', round(float(np.abs(dec[0]-dec[-1]).mean()),4), 'decoded first step', round(float(np.abs(dec[1]-dec[0]).mean()),4))
