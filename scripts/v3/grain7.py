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

def zoom(img,fn):
    cv2.imwrite(fn,cv2.resize(np.clip(img[420:630,890:1050],0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))
def zoomhp(img,fn):
    L=img.mean(2); h=L-cv2.GaussianBlur(L,(0,0),2.5)
    cv2.imwrite(fn,cv2.resize(np.clip(128+h[420:630,890:1050]*5,0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST))

# amplitude map: harmonic fill of local variance from valid
hpl=hp.mean(2)
var=(hpl-cv2.GaussianBlur(hpl,(0,0),5))**2
var3=np.repeat(var[:,:,None],3,2)
varf=harmonic(cv2.GaussianBlur(var3,(0,0),3), mask, None)[:,:,0]
sd_t=np.sqrt(np.maximum(varf,1))

# source patch from lower dial, reflect-tile
py0,py1,px0,px1=562,612,916,1002
src=hp[py0:py1,px0:px1]
print('src std',src.std())
sh,sw=src.shape[:2]
def tile(y,x):
    yy=y % (2*sh); yy=np.where(yy<sh,yy,2*sh-1-yy)
    xx=x % (2*sw); xx=np.where(xx<sw,xx,2*sw-1-xx)
    return src[yy,xx]
ys,xs=np.mgrid[0:H,0:W]
g=tile(ys+7,xs+3)
# normalize source amplitude
src_sd=g.mean(2).std()
gn=g/src_sd*sd_t[:,:,None]
out=fill+gn
out[~mask]=M[~mask]
zoom(out,'z_grainT.png'); zoomhp(out,'z_grainT_hp.png')
cv2.imwrite('bg_grainT.png',np.clip(out,0,255).astype(np.uint8))

# quilt Q2 amplitude boost
Q=cv2.imread('bg_grainQ2.png').astype(np.float32)
ql=cv2.GaussianBlur(Q,(0,0),2.5)
qhp=Q-ql
# scale hp inside mask
cur=qhp[mask].mean(1).std()
print('q std',cur)
boost=qhp.copy()
boost[mask]=qhp[mask]*(sd_t[mask]/max(cur,1e-3))[:,None]
out2=ql+boost
out2[~mask]=M[~mask]
zoom(out2,'z_grainQ3.png'); zoomhp(out2,'z_grainQ3_hp.png')
