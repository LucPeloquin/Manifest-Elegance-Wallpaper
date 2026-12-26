
import cv2, numpy as np
v8=cv2.imread('/workspace/manifest/v8/background_plate.png').astype(int)
v10=cv2.imread('/workspace/manifest/v10/background_plate.png').astype(int)
d=np.abs(v8-v10).sum(2)
mask=np.ones(d.shape,bool)
mask[:155,800:1110]=False
mask[912:,820:1110]=False
ys,xs=np.nonzero((d>0)&mask)
print('n', len(ys))
for y,x in list(zip(ys,xs))[:30]:
    print(int(y),int(x),int(d[y,x]), v8[y,x].tolist(), v10[y,x].tolist())
print('x range', xs.min(), xs.max(), 'y range', ys.min(), ys.max())
