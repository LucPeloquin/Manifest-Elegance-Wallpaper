
import cv2, numpy as np
a=cv2.imread('/workspace/manifest/v8/preview_0440.png').astype(int)
b=cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(int)
d=np.abs(a-b).sum(2)
print('dial diff max', int(d[300:800,650:1270].max()))
print('full changed', int((d>12).sum()))
ys,xs=np.nonzero(d>12)
print('y', ys.min(), ys.max(), 'x', xs.min(), xs.max())
# hands zoom
za=a[420:640,860:1060].astype(np.uint8)
zb=b[420:640,860:1060].astype(np.uint8)
cv2.imwrite('/workspace/manifest/v10/insp/hands_cmp.png', cv2.resize(np.hstack([za,zb]),None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
print('sizes', b.shape)
