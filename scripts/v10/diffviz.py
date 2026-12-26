
import cv2, numpy as np
v8=cv2.imread('/workspace/manifest/v8/background_plate.png').astype(int)
v10=cv2.imread('/workspace/manifest/v10/background_plate.png').astype(int)
d=np.abs(v8-v10).sum(2)
vis=v8.astype(np.uint8).copy()
vis[d>8]=(0,0,255)
cv2.imwrite('/workspace/manifest/v10/insp/diff_overlay.png', cv2.resize(vis,(960,540)))
# max diff outside beams
mask=np.ones(d.shape,bool)
mask[:160,820:1090]=False
mask[910:,840:1090]=False
print('max diff outside beam boxes', int(d[mask].max()), 'count>3', int((d[mask]>3).sum()), 'count>0', int((d[mask]>0).sum()))
# glow edges
for y in [10,30,50]:
    print('top',y,[(x,int(d[y,x])) for x in range(820,1100,8)])
for y in [940,1000,1060]:
    print('bot',y,[(x,int(d[y,x])) for x in range(840,1100,8)])
