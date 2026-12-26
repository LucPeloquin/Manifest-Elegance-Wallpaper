
import numpy as np, cv2
p=cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
g=np.load('/workspace/manifest/v12/glow_hp.npy').astype(np.float32)
gm=np.abs(g).mean(2)
lum=p.mean(2)

# load all source frames, grayscale
seq=[]
for i in range(240):
    seq.append(cv2.imread(f'/workspace/manifest/v12/seq/f{i:03d}.png', cv2.IMREAD_GRAYSCALE).astype(np.float32))
stack=np.stack(seq,0)
tvar=stack.std(0)
rng=stack.max(0)-stack.min(0)
print('loaded', stack.shape)

def report(name, mask):
    n=int(mask.sum())
    if n==0:
        print(name,'none'); return
    print(name,'n',n,'tvar mean',round(float(tvar[mask].mean()),3),'p95',round(float(np.percentile(tvar[mask],95)),3),'max',round(float(tvar[mask].max()),3),
          'range mean',round(float(rng[mask].mean()),3),'range p95',round(float(np.percentile(rng[mask],95)),3))

H,W=lum.shape
yy,xx=np.mgrid[0:H,0:W]
top=(yy<145)
bot=(yy>925)
band=top|bot
# dark and low glow
darklow=band&(lum<62)&(gm<1.5)
report('dark lowglow all beam bands', darklow)
report('dark lowglow top L', darklow & top & (xx<880))
report('dark lowglow top R', darklow & top & (xx>1030))
report('dark lowglow bot L', darklow & bot & (xx<880))
report('dark lowglow bot R', darklow & bot & (xx>1030))

# pixels outside glow support entirely
outside=band&((xx<750)|(xx>1145))
report('outside glow support', outside & (lum<80))

# highpass temporal: does grain pattern change?
def hp(a):
    return a-cv2.GaussianBlur(a,(0,0),1.3)

# correlation of hp of frame vs hp of frame0 on dark side pixels
f0=stack[0]
hp0=hp(f0)
# choose extreme frames
for i in [30,60,90,120,148,180,210]:
    hpi=hp(stack[i])
    for name,mask in [('top sides', darklow&top), ('bot sides', darklow&bot)]:
        a=hp0[mask]; b=hpi[mask]
        a=a-a.mean(); b=b-b.mean()
        den=np.sqrt((a*a).sum()*(b*b).sum())
        corr=float((a*b).sum()/den) if den else 0
        mad=float(np.abs(stack[i][mask]-f0[mask]).mean())
        print(f'frame {i} {name} hp corr vs f0 {corr:.3f} mean abs diff {mad:.3f}')

np.save('/workspace/manifest/v13/v12_tvar_src.npy', tvar)
