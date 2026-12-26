import cv2, numpy as np
M=cv2.imread('master_1920x1080.jpg')
H,W=M.shape[:2]
# Hour hand polygon in master coords
hour=np.array([
 [946,446],[955,444],[965,446],[973,452],[975,462],
 [975,512],[973,522],[968,530],[962,536],[955,540],
 [948,536],[942,530],[938,522],[936,512],[936,462],[938,452]
],np.int32)
# minute capsule
p0=np.array([955.2,539.8])
ang=np.deg2rad(62.0)
d=np.array([np.sin(ang),-np.cos(ang)])
n=np.array([-d[1],d[0]])
hw=17.5
tip=66
back=20
L=tip-hw
pts=[]
for t in np.linspace(0,L,20):
    pts.append(p0+t*d+hw*n)
for a in np.linspace(0,np.pi,30):
    pts.append(p0+L*d+hw*np.cos(a)*n+hw*np.sin(a)*d)
for t in np.linspace(L,0,20):
    pts.append(p0+t*d-hw*n)
for a in np.linspace(0,np.pi,30):
    pts.append(p0-hw*np.cos(a)*n-back*np.sin(a)*d)
minute=np.array(pts,np.int32)
hm=np.zeros((H,W),np.uint8); mm=np.zeros((H,W),np.uint8)
cv2.fillPoly(hm,[hour],255)
cv2.fillPoly(mm,[minute],255)
cv2.imwrite('mask_hour_v1.png',hm)
cv2.imwrite('mask_minute_v1.png',mm)
vis=M.copy()
cv2.polylines(vis,[hour],True,(0,0,255),1)
cv2.polylines(vis,[minute],True,(0,255,255),1)
cv2.circle(vis,(955,540),1,(255,0,0),-1)
crop=vis[420:580,910:1040]
cv2.imwrite('insp_masks_v1.png',cv2.resize(crop,None,fx=5,fy=5,interpolation=cv2.INTER_NEAREST))
