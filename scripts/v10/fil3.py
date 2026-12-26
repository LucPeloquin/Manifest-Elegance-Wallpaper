
import cv2, numpy as np
v8=cv2.imread('/workspace/manifest/v8/background_plate.png')
v10=cv2.imread('/workspace/manifest/v10/background_plate.png')
# right strip
a=v8[0:150,990:1060]
b=v10[0:150,990:1060]
cv2.imwrite('/workspace/manifest/v10/insp/right_strip.png', cv2.resize(np.hstack([a,b]),None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST))
hsv8=cv2.cvtColor(v8,cv2.COLOR_BGR2HSV).astype(int)
hsv10=cv2.cvtColor(v10,cv2.COLOR_BGR2HSV).astype(int)
for y in [2,8,16,24,32,40,50,70,90]:
    # local max of value in x 1000..1050
    vals=v8[y,1000:1050].max(1)
    x=1000+int(np.argmax(vals))
    print(y,'x',x,'v8',v8[y,x].tolist(),'h',hsv8[y,x,0]*2,'s',hsv8[y,x,1],'| v10',v10[y,x].tolist(),'h',hsv10[y,x,0]*2,'s',hsv10[y,x,1])
