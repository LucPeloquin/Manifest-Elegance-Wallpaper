
import cv2, numpy as np
v8=cv2.imread('/workspace/manifest/v8/background_plate.png').astype(int)
warm=v8[:,:,2]-v8[:,:,0]
for y in [150,158,165,172,185,200]:
    vals=[]
    for x in range(640,1280,10):
        vals.append(f'{x}:{int(warm[y,x])}')
    print(y, ' '.join(vals))
print('--- bottom sides')
for y in [880,900,915,925]:
    vals=[]
    for x in range(640,1280,10):
        vals.append(f'{x}:{int(warm[y,x])}')
    print(y, ' '.join(vals))
