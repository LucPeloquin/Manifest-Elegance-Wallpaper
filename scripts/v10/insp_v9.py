
import cv2, numpy as np
v8=cv2.imread('/workspace/manifest/v8/background_plate.png').astype(int)
v9=cv2.imread('/workspace/manifest/v9/background_plate.png').astype(int)
d=np.abs(v8-v9).sum(2)
print('changed frac', (d>12).mean())
# bounding rows of change
ys,xs=np.nonzero(d>12)
print('y range', ys.min(), ys.max(), 'x range', xs.min(), xs.max())
# column profile of change
for y in range(0,1080,20):
    row=d[y]>12
    if row.any():
        xx=np.nonzero(row)[0]
        print(y, xx.min(), xx.max(), row.sum())
top=np.hstack([v8[0:300,800:1120], v9[0:300,800:1120]]).astype(np.uint8)
bot=np.hstack([v8[780:1080,800:1120], v9[780:1080,800:1120]]).astype(np.uint8)
cv2.imwrite('/workspace/manifest/v10/insp/v9_top_cmp.png', cv2.resize(top,None,fx=1.6,fy=1.6,interpolation=cv2.INTER_CUBIC))
cv2.imwrite('/workspace/manifest/v10/insp/v9_bot_cmp.png', cv2.resize(bot,None,fx=1.6,fy=1.6,interpolation=cv2.INTER_CUBIC))
