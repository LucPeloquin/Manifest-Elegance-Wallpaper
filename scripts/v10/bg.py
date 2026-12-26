
import cv2, numpy as np
v8=cv2.imread('/workspace/manifest/v8/background_plate.png').astype(int)
warm=v8[:,:,2]-v8[:,:,0]
# background samples
for (y,x) in [(20,700),(20,1200),(500,200),(1000,700),(30,800),(30,1100),(1050,800),(1050,1120)]:
    print(y,x,v8[y,x].tolist(),'warm',warm[y,x])
# glow falloff at top y=20
print('y20', [(x,int(warm[20,x]), v8[20,x].tolist()) for x in range(780,1140,12)])
print('y1040', [(x,int(warm[1040,x]), v8[1040,x].tolist()) for x in range(780,1140,12)])
