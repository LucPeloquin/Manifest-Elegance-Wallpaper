
import cv2, numpy as np
v8=cv2.imread('/workspace/manifest/v8/background_plate.png')
v10=cv2.imread('/workspace/manifest/v10/background_plate.png')
w=cv2.imread('/workspace/manifest/v10/insp/weight.png',0)
for y in [4,15,30,45,60,80,100]:
    # find brightest pixels on right half
    row=v10[y,980:1060].astype(int)
    val=row.max(1)
    idx=np.argsort(val)[-6:]
    print('y',y)
    for i in sorted(idx):
        x=980+i
        print('  x',x,'v8',v8[y,x].tolist(),'v10',v10[y,x].tolist(),'w',int(w[y,x]))
