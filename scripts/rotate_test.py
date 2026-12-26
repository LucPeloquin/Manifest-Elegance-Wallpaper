import cv2, numpy as np
M=cv2.imread('master_1920x1080.jpg').astype(np.float32)
B=cv2.imread('background_plate.png').astype(np.float32)
H,W=M.shape[:2]
delta=M-B
hour=np.load('hour_poly_master.npy'); minute=np.load('minute_poly_master.npy')
hm=np.zeros((H,W),np.uint8); mm=np.zeros((H,W),np.uint8)
cv2.fillPoly(hm,[hour],255); cv2.fillPoly(mm,[minute],255)
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
hm=cv2.dilate(hm,k); mm=cv2.dilate(mm,k)
# exclude hub from moving delta so pin stays
hub=np.zeros((H,W),np.uint8)
cv2.circle(hub,(955,540),22,255,-1)
hands=cv2.bitwise_or(hm,mm)
hands[hub>0]=0
# feather
alpha=cv2.GaussianBlur(hands.astype(np.float32)/255,(0,0),0.8)
d=delta*alpha[:,:,None]
# recomposite original
rec=np.clip(B+d,0,255).astype(np.uint8)
cv2.imwrite('recomposite_original.png',rec)
# rotate delta by 80 degrees around pivot
piv=(955.2,539.8)
R=cv2.getRotationMatrix2D(piv, -80, 1.0)  # negative = clockwise? OpenCV positive is CCW
dr=cv2.warpAffine(d,R,(W,H),flags=cv2.INTER_LINEAR,borderValue=0)
rot=np.clip(B+dr,0,255).astype(np.uint8)
cv2.imwrite('preview_rotated.png',rot)
# another angle
R2=cv2.getRotationMatrix2D(piv, 140, 1.0)
dr2=cv2.warpAffine(d,R2,(W,H),flags=cv2.INTER_LINEAR,borderValue=0)
rot2=np.clip(B+dr2,0,255).astype(np.uint8)
cv2.imwrite('preview_rotated2.png',rot2)
cv2.imwrite('insp_rec.png',cv2.resize(rec[420:580,910:1040],None,fx=4,fy=4))
cv2.imwrite('insp_rot.png',cv2.resize(rot[420:580,900:1060],None,fx=4,fy=4))
cv2.imwrite('insp_rot2.png',cv2.resize(rot2[400:600,880:1080],None,fx=3,fy=3))
# diff rec vs master
print('rec diff',np.abs(rec.astype(float)-M).mean(), 'max', np.abs(rec.astype(float)-M).max())
print('clip high', (B+dr>255).sum(), 'clip low', (B+dr<0).sum())
