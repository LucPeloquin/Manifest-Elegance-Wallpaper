import numpy as np,cv2
from common import *
M,B=load()
H,W=M.shape[:2]
low=cv2.GaussianBlur(M,(0,0),2.5)
hp=M-low
mask=np.load('mask_d4.npy')
fill=cv2.imread('bgh_d4_low.png').astype(np.float32)
rng=np.random.default_rng(11)
don=[]
for (y0,y1,x0,x1) in [(455,520,880,915),(500,550,880,920),(560,610,915,945)]:
    don.append(hp[y0:y1,x0:x1].reshape(-1,3))
don=np.concatenate(don)
# luminance donor
dl=don.mean(1)
field=np.zeros((H,W),np.float32)
sel=rng.integers(0,len(dl),H*W)
field[:]=dl[sel].reshape(H,W)
# chroma residual
chr=don-dl[:,None]

def zoom(img,fn):
    cv2.imwrite(fn,cv2.resize(np.clip(img[420:630,890:1050],0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))

ref=hp[455:520,880:915].mean(2)
print('ref lag', np.corrcoef(ref[:,:-1].ravel(), ref[:,1:].ravel())[0,1])
for sig in [0.45,0.6,0.75]:
    f=cv2.GaussianBlur(field,(0,0),sig)
    f=f/f.std()*ref.std()
    print(sig,'lag',np.corrcoef(f[:,:-1].ravel(),f[:,1:].ravel())[0,1])
    # chroma: same spatial pattern scaled? use separate chroma noise small
    g=np.repeat(f[:,:,None],3,2)
    # add chroma
    cs=rng.integers(0,len(chr),H*W)
    ch=chr[cs].reshape(H,W,3)
    ch=cv2.GaussianBlur(ch,(0,0),sig)
    g=g+ch*0.6
    out=fill+g
    out[~mask]=M[~mask]
    zoom(out,f'z_grainF{sig}.png')
    cv2.imwrite(f'bg_grainF{sig}.png',np.clip(out,0,255).astype(np.uint8))
