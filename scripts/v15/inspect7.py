
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
low = cv2.GaussianBlur(p,(0,0),6)
for y in [10,40,70,100,130,145,925,950,990,1030,1070]:
    vals=[]
    for x in range(560,1400,30):
        vals.append(int(low[y,x:x+30].mean()))
    print(y, vals)
# vertical trend of side background
for x0,x1 in [(620,720),(1180,1280)]:
    print('col',x0,[int(low[y,x0:x1].mean()) for y in range(0,180,10)])
    print('colb',x0,[int(low[y,x0:x1].mean()) for y in range(900,1080,10)])
