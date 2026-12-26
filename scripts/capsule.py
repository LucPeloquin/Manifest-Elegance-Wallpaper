import cv2, numpy as np, sys
hw=float(sys.argv[1]); tip=float(sys.argv[2]); back=float(sys.argv[3]); ang=np.deg2rad(float(sys.argv[4]))
D=cv2.cvtColor(cv2.imread('insp_dark.png',0),cv2.COLOR_GRAY2BGR)
C=cv2.imread('closeup_650x1100.png').copy()
p0=np.array([277.,700.])
d=np.array([np.sin(ang), -np.cos(ang)])
n=np.array([-d[1], d[0]])
L=tip-hw
pts=[]
for t in np.linspace(0, L, 16):
    pts.append(p0 + t*d + hw*n)
for a in np.linspace(0, np.pi, 28):
    pts.append(p0 + L*d + hw*np.cos(a)*n + hw*np.sin(a)*d)
for t in np.linspace(L, 0, 16):
    pts.append(p0 + t*d - hw*n)
for a in np.linspace(0, np.pi, 28):
    pts.append(p0 - hw*np.cos(a)*n - back*np.sin(a)*d)
poly=np.array(pts,np.int32)
for img in (D,C):
    cv2.polylines(img,[poly],True,(0,0,255),2)
cv2.imwrite('insp_cap_d.png',cv2.resize(D[420:840,150:660],None,fx=1.5,fy=1.5))
cv2.imwrite('insp_cap_c.png',cv2.resize(C[420:840,150:660],None,fx=1.5,fy=1.5))
np.save('minute_poly.npy',poly)
