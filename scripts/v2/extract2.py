import numpy as np, cv2
from geom import *
M = cv2.imread('../master_1920x1080.jpg').astype(np.float32)
B = cv2.imread('bg_full2.png').astype(np.float32)
H,W=M.shape[:2]
diff=M-B
mag=np.linalg.norm(diff,axis=2)
mag_s=cv2.GaussianBlur(mag,(0,0),0.7)

uh,vh=grid_local(HOUR_ANG)
um,vm=grid_local(MIN_ANG)
ys,xs=np.mgrid[0:H,0:W]
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)

def ring(u,v,outer,inner):
    return (sd_round_rect(u,v,*outer)<=0)&(sd_round_rect(u,v,*inner)>=0)

hm=ring(uh,vh,(20.2,7.0,99.2,10.5),(6.2,23.0,86.2,4.0))
mm=ring(um,vm,(19.8,7.0,79.5,10.0),(6.0,21.0,67.2,4.0))
hub=rad<18.6

# alpha from magnitude, normalized by local max along? use global scale per hand later
# Use local max
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
local_max=cv2.dilate(mag_s,k)
alpha=np.clip(mag_s/np.maximum(local_max,10.0),0,1)
alpha[mag_s<7]=0

# foreground
a=np.clip(alpha,0.2,1)
F=(M-(1-a)[:,:,None]*B)/a[:,:,None]
F=np.clip(F,0,255)

np.save('alpha2.npy', alpha)
np.save('F2.npy', F)
np.save('hour_ring2.npy', hm)
np.save('minute_ring2.npy', mm)

cv2.imwrite('z_alpha2.png', cv2.resize((alpha[420:630,890:1050]*255).astype(np.uint8),None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST))
gray=np.full_like(M,80)
comp=alpha[:,:,None]*F+(1-alpha[:,:,None])*gray
cv2.imwrite('z_sprite2.png', cv2.resize(comp[420:630,890:1050].astype(np.uint8),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
print('done')
