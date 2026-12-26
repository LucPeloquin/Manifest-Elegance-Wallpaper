
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
gray = p.mean(2)
def hp(a,s=1.5): return a - cv2.GaussianBlur(a,(0,0),s)
h = hp(gray)
# local hp std in windows
for y0,y1 in [(10,50),(50,90),(90,140),(930,980),(980,1030),(1030,1075)]:
    vals=[]
    for x0 in range(680,1240,20):
        vals.append(round(float(h[y0:y1,x0:x0+20].std()),1))
    print(y0,y1,vals)
# brightness
for y0,y1 in [(10,50),(50,90),(90,140),(930,980),(980,1030),(1030,1075)]:
    vals=[]
    for x0 in range(680,1240,20):
        vals.append(round(float(gray[y0:y1,x0:x0+20].mean()),0))
    print('b',y0,y1,vals)
