
import cv2, numpy as np
v8=cv2.imread('/workspace/manifest/v8/background_plate.png')
hsv=cv2.cvtColor(v8,cv2.COLOR_BGR2HSV).astype(int)
H,W=v8.shape[:2]
print('TOP beam rows: y, x-extent of warm pixels, median hue(deg), median sat, median val')
for y in list(range(0,160,8)):
    row=v8[y,820:1100].astype(int)
    warm=(row[:,2]-row[:,0])
    m=warm>25
    xs=np.nonzero(m)[0]
    if len(xs)==0:
        print(y,'none'); continue
    hh=hsv[y,820+xs,0]*2; ss=hsv[y,820+xs,1]; vv=hsv[y,820+xs,2]
    print(y, 820+xs.min(), 820+xs.max(), len(xs), int(np.median(hh)), int(np.median(ss)), int(np.median(vv)))
print('BOTTOM')
for y in list(range(900,1080,8)):
    row=v8[y,820:1100].astype(int)
    warm=(row[:,2]-row[:,0])
    m=warm>25
    xs=np.nonzero(m)[0]
    if len(xs)==0:
        print(y,'none'); continue
    hh=hsv[y,820+xs,0]*2; ss=hsv[y,820+xs,1]; vv=hsv[y,820+xs,2]
    print(y, 820+xs.min(), 820+xs.max(), len(xs), int(np.median(hh)), int(np.median(ss)), int(np.median(vv)))

# bracelet vertical extent: look at center column brightness
g=cv2.cvtColor(v8,cv2.COLOR_BGR2GRAY)
for y in range(100,200,4):
    print('top center', y, int(g[y,955]), v8[y,955].tolist())
for y in range(880,980,4):
    print('bot center', y, int(g[y,955]), v8[y,955].tolist())
