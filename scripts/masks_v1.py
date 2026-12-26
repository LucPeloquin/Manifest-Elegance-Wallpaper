import cv2, numpy as np
C=cv2.imread('closeup_650x1100.png')
# hour outer polygon approximate
hour=np.array([
 [248,252],[270,240],[320,240],[350,252],[362,275],
 [364,500],[360,540],[345,575],[320,610],[300,640],
 [277,660],
 [255,640],[245,610],[235,575],[232,540],[230,500],
 [232,300],[236,270]
],np.int32)
vis=C.copy()
cv2.polylines(vis,[hour],True,(0,0,255),2)
cv2.circle(vis,(277,700),3,(0,255,255),-1)
cv2.imwrite('insp_hour_poly.png',cv2.resize(vis[220:760,180:420],None,fx=2,fy=2))
