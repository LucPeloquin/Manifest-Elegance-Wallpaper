import numpy as np,cv2
from common import *
M,B=load()
H,W=M.shape[:2]
low=cv2.GaussianBlur(M,(0,0),2.5)
hp=(M-low).mean(2)
mask=np.load('mask_d4.npy')
dial=np.zeros((H,W),bool); dial[424:552,878:1030]=True; dial[552:616,912:1004]=True
valid=(~mask)&dial
# local std map
mu=cv2.GaussianBlur(hp,(0,0),4)
sd=np.sqrt(np.maximum(cv2.GaussianBlur((hp-mu)**2,(0,0),4),1e-3))
cv2.imwrite('z_sd.png',cv2.resize(np.clip(sd[420:630,890:1050]*12,0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST))
print('sd valid median',np.median(sd[valid]), np.percentile(sd[valid],[10,90]))
# chroma of grain
g=(M-low)
print('corr channels', np.corrcoef(g[valid].T))
