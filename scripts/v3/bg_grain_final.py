import numpy as np,cv2
from common import *
M,B0=load()
base=cv2.imread('bg_perp_3.png').astype(np.float32)
mask=np.load('stroke_mask.npy')
H,W=mask.shape
lowM=cv2.GaussianBlur(M,(0,0),2.2)
hp=M-lowM
lowB=cv2.GaussianBlur(base,(0,0),2.2)
# grain from master outside strokes, copied by nearest valid? use filtered noise matched
rng=np.random.default_rng(5)
# collect donor grain from dial near hands but not strokes
ys,xs=np.mgrid[0:H,0:W]
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
dial=np.zeros((H,W),bool); dial[426:552,880:1028]=True; dial[552:612,914:1002]=True
valid=(~mask)&dial&(rad>22)
don=hp[valid]
# luminance
field=np.zeros((H,W),np.float32)
sel=rng.integers(0,len(don),H*W)
field[:]=don[sel].mean(1).reshape(H,W)
f=cv2.GaussianBlur(field,(0,0),0.62)
f=f/f.std()*don.mean(1).std()
chr=don-don.mean(1)[:,None]
cs=rng.integers(0,len(chr),H*W)
ch=chr[cs].reshape(H,W,3)
ch=cv2.GaussianBlur(ch,(0,0),0.62)
g=f[:,:,None]+ch*0.5
out=lowB+g
# only replace stroke mask; keep original elsewhere including interiors
out[~mask]=M[~mask]
# feather mask edge
m=cv2.GaussianBlur(mask.astype(np.float32),(0,0),0.6)
out=out*m[:,:,None]+M*(1-m[:,:,None])
out[~cv2.dilate(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)]=M[~cv2.dilate(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)]
cv2.imwrite('background_plate.png',np.clip(out,0,255).astype(np.uint8))
cv2.imwrite('z_bg_final.png',cv2.resize(np.clip(out[420:630,890:1050],0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))
print('grain std', g[mask].std(0), 'ref', hp[valid].std(0))
