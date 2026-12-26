
import cv2, numpy as np
v8=cv2.imread('/workspace/manifest/v8/background_plate.png').astype(int)
v10=cv2.imread('/workspace/manifest/v10/background_plate.png').astype(int)
d=np.abs(v8-v10).sum(2)
m=d>12
print('changed frac', m.mean(), 'count', int(m.sum()))
ys,xs=np.nonzero(m)
print('y', ys.min(), ys.max(), 'x', xs.min(), xs.max())
# changes outside central column or inside bracelet band
outside = m.copy()
outside[:, 760:1160] = False
print('changed outside x 760-1160', int(outside.sum()))
mid = m[155:914]
print('changed in bracelet band y155-914', int(mid.sum()))
for y in range(0,1080,20):
    row=m[y]
    if row.any():
        xx=np.nonzero(row)[0]
        print(y, xx.min(), xx.max(), int(row.sum()))
top=np.hstack([v8[0:300,780:1140], v10[0:300,780:1140]]).astype(np.uint8)
bot=np.hstack([v8[780:1080,780:1140], v10[780:1080,780:1140]]).astype(np.uint8)
cv2.imwrite('/workspace/manifest/v10/insp/cmp_top.png', cv2.resize(top,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC))
cv2.imwrite('/workspace/manifest/v10/insp/cmp_bot.png', cv2.resize(bot,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC))
cv2.imwrite('/workspace/manifest/v10/insp/full.png', cv2.resize(v10.astype(np.uint8),(960,540)))
