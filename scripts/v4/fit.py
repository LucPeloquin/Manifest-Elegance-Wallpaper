import numpy as np,cv2
from common import *
M,B0=load()
H,W=M.shape[:2]
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
ha=np.load('../v3/ha_t.npy')
relx=xs-PIV[0]; rely=ys-PIV[1]
u=relx; v=-rely
def sd_rr(u,v,uc,half_w,v0,v1,r):
    cy=(v0+v1)/2; hy=(v1-v0)/2
    qx=np.abs(u-uc)-(half_w-r)
    qy=np.abs(v-cy)-(hy-r)
    outside=np.sqrt(np.maximum(qx,0)**2+np.maximum(qy,0)**2)
    inside=np.minimum(np.maximum(qx,qy),0)
    return outside+inside-r
best=None
sl=(slice(420,545),slice(915,995))
u=u[sl]; v=v[sl]
for uc in np.arange(-2,1.01,0.25):
  for hw in np.arange(15,19.01,0.25):
    for v1 in np.arange(96,102.01,0.5):
      for r in np.arange(5,11.01,0.5):
        sd=sd_rr(u,v,uc,hw,10,v1,r)
        # outer boundary where alpha ~0.5 outer edge
        pass
# simpler: compare alpha>0.5 mask with ring outer
mask=(ha>0.5)[sl]
res=[]
for uc in np.arange(-2.5,1.01,0.25):
  for hw in np.arange(14.5,19.01,0.25):
    for v1 in np.arange(95,102.01,0.5):
      for r in np.arange(4,12.01,0.5):
        for v0 in [12,16,20]:
          sd=sd_rr(u,v,uc,hw,v0,v1,r)
          inside=sd<=0
          # only compare region v>24 (exclude base)
          reg=(v>24)
          inter=(inside&mask&reg).sum(); union=((inside|mask)&reg).sum()
          res.append((inter/union,uc,hw,v0,v1,r))
res.sort(reverse=True)
for t in res[:8]: print(t)
