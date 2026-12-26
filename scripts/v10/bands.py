
import cv2, numpy as np
v8=cv2.imread('/workspace/manifest/v8/background_plate.png')
# grid overlay on top and bottom regions
def grid(im, x0, y0, step=20):
    o=im.copy()
    H,W=o.shape[:2]
    for x in range(0,W,step):
        cv2.line(o,(x,0),(x,H),(80,80,80),1)
        if (x0+x)%100==0: cv2.putText(o,str(x0+x),(x+1,10),cv2.FONT_HERSHEY_SIMPLEX,0.3,(255,255,255),1)
    for y in range(0,H,step):
        cv2.line(o,(0,y),(W,y),(80,80,80),1)
        if (y0+y)%40==0: cv2.putText(o,str(y0+y),(2,y+10),cv2.FONT_HERSHEY_SIMPLEX,0.3,(255,255,255),1)
    return o
top=v8[0:220,700:1220]
bot=v8[860:1080,700:1220]
cv2.imwrite('/workspace/manifest/v10/insp/grid_top.png', cv2.resize(grid(top,700,0),None,fx=1.8,fy=1.8,interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v10/insp/grid_bot.png', cv2.resize(grid(bot,700,860),None,fx=1.8,fy=1.8,interpolation=cv2.INTER_NEAREST))
