import numpy as np,cv2
from common import *
M,B=load()
H,W=M.shape[:2]
low=cv2.GaussianBlur(M,(0,0),2.5)
hp=M-low
name='d4'
mask=np.load(f'mask_{name}.npy')
fill=cv2.imread(f'bgh_{name}_low.png').astype(np.float32)
dial=np.zeros((H,W),bool); dial[424:552,878:1030]=True; dial[552:616,912:1004]=True
valid=(~mask)&dial
# distance to valid
dist,lbl=cv2.distanceTransformWithLabels((~valid).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
vy,vx=np.nonzero(valid)
# labels are 1-based index into zero pixels? check
print(lbl.max(), len(vy))
# map label -> coord
coords=np.zeros((lbl.max()+1,2),np.int32)
coords[lbl[vy,vx]]=np.stack([vy,vx],1)
nn=coords[lbl]

def zoomhp(img,fn):
    L=img.mean(2); h=L-cv2.GaussianBlur(L,(0,0),2.5)
    cv2.imwrite(fn,cv2.resize(np.clip(128+h[420:630,890:1050]*5,0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST))
def zoom(img,fn):
    cv2.imwrite(fn,cv2.resize(np.clip(img[420:630,890:1050],0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))

# A: nearest neighbor grain
gA=hp.copy(); gA[mask]=hp[nn[:,:,0],nn[:,:,1]][mask]
A=fill+gA; A[~mask]=M[~mask]
# B: random donor from valid dial
rng=np.random.default_rng(3)
sel=rng.integers(0,len(vy),mask.sum())
gB=hp.copy(); gB[mask]=hp[vy[sel],vx[sel]]
Bs=fill+gB; Bs[~mask]=M[~mask]
# C: mirror across? use offset candidates per pixel: search offsets
for img,fn in [(A,'A'),(Bs,'B')]:
    zoom(img,f'z_grain{fn}.png'); zoomhp(img,f'z_grain{fn}_hp.png')
    cv2.imwrite(f'bg_grain{fn}.png',np.clip(img,0,255).astype(np.uint8))
print('std hp valid', hp[valid].std(0), 'std nn', gA[mask].std(0))
