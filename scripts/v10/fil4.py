
import cv2, numpy as np
v8=cv2.imread('/workspace/manifest/v8/background_plate.png')
v10=cv2.imread('/workspace/manifest/v10/background_plate.png')
h8=cv2.cvtColor(v8,cv2.COLOR_BGR2HSV).astype(int)
h10=cv2.cvtColor(v10,cv2.COLOR_BGR2HSV).astype(int)
print('track right filament: for each y, x of max value in 990..1055')
for y in range(0,150,6):
    vals=v8[y,990:1055].astype(int).max(1)
    x=990+int(np.argmax(vals))
    print(f'y{y:3d} x{x} v8 {v8[y,x].tolist()} h{h8[y,x,0]*2} s{h8[y,x,1]} | v10 {v10[y,x].tolist()} h{h10[y,x,0]*2} s{h10[y,x,1]}')
print('body center x 940')
for y in range(0,150,6):
    x=940
    print(f'y{y:3d} v8 {v8[y,x].tolist()} h{h8[y,x,0]*2} | v10 {v10[y,x].tolist()} h{h10[y,x,0]*2}')
