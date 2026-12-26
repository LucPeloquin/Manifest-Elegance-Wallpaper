
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
low = cv2.GaussianBlur(p,(0,0),3)
B,G,R=low[:,:,0],low[:,:,1],low[:,:,2]
chroma=np.maximum.reduce([R,G,B])-np.minimum.reduce([R,G,B])
# warm: R-B
warm=R-B
xs=list(range(760,1160,16))
print('x',xs)
for y in [920,928,940,960,990,1030,1070]:
    print('c',y,[int(chroma[y,x]) for x in xs])
    print('w',y,[int(warm[y,x]) for x in xs])
    print('l',y,[int(low[y,x].mean()) for x in xs])
