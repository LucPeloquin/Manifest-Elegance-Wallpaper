
import cv2, numpy as np
v8=cv2.imread('/workspace/manifest/v8/background_plate.png')
v10=cv2.imread('/workspace/manifest/v10/background_plate.png')
w=cv2.imread('/workspace/manifest/v10/insp/weight.png',0)
h8=cv2.cvtColor(v8,cv2.COLOR_BGR2HSV).astype(int)
h10=cv2.cvtColor(v10,cv2.COLOR_BGR2HSV).astype(int)
for y in [5,20,40,60,80,100,120,140]:
    parts=[]
    for x in range(850,1060,10):
        parts.append(f'{x}:{h8[y,x,0]*2}->{h10[y,x,0]*2}')
    print('TOP', y, ' '.join(parts))
for y in [930,950,970,990,1010,1030,1050,1070]:
    parts=[]
    for x in range(860,1060,10):
        parts.append(f'{x}:{h8[y,x,0]*2}->{h10[y,x,0]*2}')
    print('BOT', y, ' '.join(parts))
