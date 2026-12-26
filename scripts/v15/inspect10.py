
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
low = cv2.GaussianBlur(p,(0,0),4)
B,G,R = low[:,:,0], low[:,:,1], low[:,:,2]
chroma = np.maximum.reduce([R,G,B]) - np.minimum.reduce([R,G,B])
xs=list(range(700,1220,20))
print('chroma bottom')
print('x', xs)
for y in range(916,1080,8):
    print(y, [int(chroma[y,x]) for x in xs])
print('luma')
lum=low.mean(2)
for y in range(916,1080,8):
    print(y, [int(lum[y,x]) for x in xs])
print('chroma top')
for y in range(0,150,10):
    print(y, [int(chroma[y,x]) for x in xs])
