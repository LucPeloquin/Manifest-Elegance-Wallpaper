import numpy as np,cv2
from common import *
M,B=load()
H,W=M.shape[:2]
low=cv2.GaussianBlur(M,(0,0),2.5)
hp=M-low
mask=np.load('mask_d4.npy')
fill=cv2.imread('bgh_d4_low.png').astype(np.float32)

def zoom(img,fn):
    cv2.imwrite(fn,cv2.resize(np.clip(img[420:630,890:1050],0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))

# clean patches
patches=[]
for (y0,y1,x0,x1) in [(455,520,880,915),(500,550,880,920),(560,610,915,945),(560,610,975,1000),(575,612,940,975)]:
    patches.append(hp[y0:y1,x0:x1])
    print((y0,x0), hp[y0:y1,x0:x1].std(axis=(0,1)))

# spectrum via autocorrelation average
N=32
acc=np.zeros((N,N,3))
cnt=0
for p in patches:
    p=p-p.mean((0,1))
    h,w=p.shape[:2]
    # use windows
    for yy in range(0,h-N+1,8):
        for xx in range(0,w-N+1,8):
            win=p[yy:yy+N,xx:xx+N]
            for c in range(3):
                F=np.fft.fft2(win[:,:,c])
                acc[:,:,c]+=np.abs(F)**2
            cnt+=1
acc/=cnt
# synthesize
rng=np.random.default_rng(7)
noise=rng.normal(size=(N*4,N*4,3))
# tile spectrum
# simpler: generate N x N and tile? use full size
SH,SW=256,256
noise=rng.normal(size=(SH,SW,3))
synth=np.zeros_like(noise)
for c in range(3):
    # resize spectrum? acc is N
    spec=np.sqrt(acc[:,:,c])
    spec_full=cv2.resize(np.fft.fftshift(spec),(SW,SH),interpolation=cv2.INTER_LINEAR)
    spec_full=np.fft.ifftshift(spec_full)
    F=np.fft.fft2(noise[:,:,c])
    synth[:,:,c]=np.fft.ifft2(F*spec_full).real
synth-=synth.mean((0,1))
# scale to patch std
refstd=np.mean([p.std((0,1)) for p in patches],0)
synth=synth/synth.std((0,1))*refstd
print('refstd',refstd,'synth',synth.std((0,1)))

g=np.zeros_like(hp)
g[:SH,:SW]=synth
# place
grain=hp.copy()
sub=synth[0:H,0:W]
# use offset so mask area gets synth
grain_s=synth[20:20+H, 20:20+W] if SH>=H else None
# just index modulo
yy=np.arange(H)%SH; xx=np.arange(W)%SW
grain_s=synth[yy][:,xx]
out=fill+grain_s
out[~mask]=M[~mask]
zoom(out,'z_grainS.png')
cv2.imwrite('bg_grainS.png',np.clip(out,0,255).astype(np.uint8))

# also random donor from these patches only
don=[]
for (y0,y1,x0,x1) in [(455,520,880,915),(500,550,880,920),(560,610,915,945),(560,610,975,1000)]:
    don.append(hp[y0:y1,x0:x1].reshape(-1,3))
don=np.concatenate(don)
sel=rng.integers(0,len(don),mask.sum())
gd=hp.copy(); gd[mask]=don[sel]
out=fill+gd; out[~mask]=M[~mask]
zoom(out,'z_grainR2.png')
print('don std',don.std(0))
