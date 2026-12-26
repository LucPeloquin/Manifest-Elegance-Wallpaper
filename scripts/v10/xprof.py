
import cv2, numpy as np
v8=cv2.imread('/workspace/manifest/v8/background_plate.png').astype(int)
warm=v8[:,:,2]-v8[:,:,0]
for y in [10,40,70,100,130,145,160,175,930,960,1000,1040,1070]:
    segs=[]
    row=warm[y]
    inseg=False
    for x in range(600,1320):
        if row[x]>18 and not inseg:
            s=x; inseg=True
        elif row[x]<=18 and inseg:
            segs.append((s,x-1,int(row[s:x].max()))); inseg=False
    if inseg: segs.append((s,1319,int(row[s:].max())))
    print(y, segs)
