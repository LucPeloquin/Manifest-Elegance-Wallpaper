import numpy as np,cv2
from common import *
M,B0=load()
H,W=M.shape[:2]
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
ha=np.load('ha1.npy')
# local hour coords
relx=xs-PIV[0]; rely=ys-PIV[1]
u=relx; v=-rely
# mirror u around center uc=-1
uc=-1.0
# sample mirrored
# point mirrored: u' = 2*uc - u
# image x = PIV.x + u, y = PIV.y - v
mu=2*uc-u
mx=(PIV[0]+mu).astype(np.float32)
my=(PIV[1]-v).astype(np.float32)
Mm=cv2.remap(M,mx,my,cv2.INTER_LINEAR)
ham=cv2.remap(ha,mx,my,cv2.INTER_LINEAR)
# where hour stroke and mirrored is brighter and mirrored is stroke
lum=M.mean(2); lumm=Mm.mean(2)
use=(ha>0.35)&(ham>0.35)&(lumm>lum+25)
Fh=M.copy()
Fh[use]=Mm[use]
print('replaced',use.sum())
np.save('Fh_repair.npy',Fh)
np.save('use_repair.npy',use)
gray=np.full_like(M,60)
comp=ha[:,:,None]*Fh+(1-ha[:,:,None])*gray
cv2.imwrite('spr_h_rep.png',cv2.resize(np.clip(comp[420:630,890:1050],0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))
