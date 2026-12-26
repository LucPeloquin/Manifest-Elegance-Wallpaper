
import numpy as np, cv2
cap=cv2.VideoCapture('/workspace/manifest/v12/manifest_wisps_loop.mp4')
dec=[]
while True:
    ok,fr=cap.read()
    if not ok: break
    dec.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32))
dec=np.stack(dec)
print('decoded', dec.shape)
src=[]
for i in range(240):
    src.append(cv2.imread(f'/workspace/manifest/v12/seq/f{i:03d}.png', cv2.IMREAD_GRAYSCALE).astype(np.float32))
src=np.stack(src)
p=cv2.imread('/workspace/manifest/v10/preview_0440.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)
g=np.load('/workspace/manifest/v12/glow_hp.npy').astype(np.float32)
gm=np.abs(g).mean(2)
lum=p
H,W=p.shape
yy,xx=np.mgrid[0:H,0:W]
band=(yy<145)|(yy>925)
darklow=band&(lum<62)&(gm<1.5)

def tvar(stack, mask):
    t=stack.std(0)
    return float(t[mask].mean()), float(np.percentile(t[mask],95)), float(t[mask].max())

print('src darklow tvar', tvar(src, darklow))
print('dec darklow tvar', tvar(dec, darklow))
err=np.abs(dec-src)
print('decode error darklow mean', float(err[:,darklow].mean()), 'p95', float(np.percentile(err[:,darklow],95)), 'max', float(err[:,darklow].max()))
print('decode error full mean', float(err.mean()))

# side bands including slightly brighter halo but dark-ish
side=band&(lum<75)&(gm<4)&(((xx>680)&(xx<870))|((xx>1040)&(xx<1240)))
print('src side tvar', tvar(src, side))
print('dec side tvar', tvar(dec, side))
print('decode error side mean', float(err[:,side].mean()), 'p95', float(np.percentile(err[:,side],95)))

# temporal difference amplification: compare consecutive decoded vs source in side
def hpstd(stack, mask):
    # std of highpass over time, averaged
    acc=[]
    for i in range(0,240,10):
        h=stack[i]-cv2.GaussianBlur(stack[i],(0,0),1.2)
        acc.append(h)
    return acc
# correlation of highpass dark grain across decoded frames
def hp(a):
    return a-cv2.GaussianBlur(a,(0,0),1.2)
for label,stack in [('src',src),('dec',dec)]:
    h0=hp(stack[0])
    for i in [60,120,148]:
        hi=hp(stack[i])
        a=h0[darklow]-h0[darklow].mean(); b=hi[darklow]-hi[darklow].mean()
        corr=float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
        print(label,'frame',i,'dark hp corr',round(corr,4),'mad',round(float(np.abs(stack[i][darklow]-stack[0][darklow]).mean()),3))
