
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
low = cv2.GaussianBlur(p,(0,0),5).mean(2)
# print grid bottom
xs=list(range(700,1220,20))
print('x', xs)
for y in range(912,1000,4):
    print(y, [int(low[y,x]) for x in xs])
print('---top near bracelet')
for y in range(120,156,4):
    print(y, [int(low[y,x]) for x in xs])
