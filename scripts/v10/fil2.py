
import cv2, numpy as np
v10=cv2.imread('/workspace/manifest/v10/background_plate.png').astype(int)
v8=cv2.imread('/workspace/manifest/v8/background_plate.png').astype(int)
hsv=cv2.cvtColor(v10.astype(np.uint8),cv2.COLOR_BGR2HSV).astype(int)
# yellow-ish: hue 20-50 deg, saturated, in top beam far region
for y in range(0,70,5):
    xs=[]
    for x in range(840,1080):
        h=hsv[y,x,0]*2
        s=hsv[y,x,1]
        if 18 <= h <= 55 and s > 80 and v10[y,x,2] > 120:
            xs.append(x)
    print(y, xs[:40], 'count', len(xs))
