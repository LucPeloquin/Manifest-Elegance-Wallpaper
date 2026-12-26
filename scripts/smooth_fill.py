import cv2, numpy as np
M=cv2.imread('master_1920x1080.jpg')
F=cv2.imread('fill_dir2_full.png')
H,W=M.shape[:2]
hour=np.load('hour_poly_master.npy')
minute=np.load('minute_poly_master.npy')
hm=np.zeros((H,W),np.uint8); mm=np.zeros((H,W),np.uint8)
cv2.fillPoly(hm,[hour],255); cv2.fillPoly(mm,[minute],255)
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
rem=cv2.bitwise_or(cv2.dilate(hm,k),cv2.dilate(mm,k))

slope=-0.926
ang=np.degrees(np.arctan2(slope,1.0))
print('ang',ang)
# rotate so edge direction is horizontal, blur horizontally, rotate back
center=(W/2,H/2)
R=cv2.getRotationMatrix2D(center,-ang,1.0)
rot=cv2.warpAffine(F,R,(W,H),flags=cv2.INTER_LINEAR)
# horizontal blur
blur=cv2.GaussianBlur(rot,(0,0),sigmaX=6,sigmaY=0.6)
Rinv=cv2.getRotationMatrix2D(center,ang,1.0)
back=cv2.warpAffine(blur,Rinv,(W,H),flags=cv2.INTER_LINEAR)
out=F.copy()
# only replace interior of rem, keep boundary blend
mask=rem.copy()
out[mask>0]=back[mask>0]
# feather boundary
mf=cv2.GaussianBlur(mask.astype(np.float32)/255,(0,0),1.0)
mf=mf[:,:,None]
blend=F.astype(np.float32)*(1-mf)+out.astype(np.float32)*mf
# but outside rem, F is original. feather mixes original and smoothed near edge. ok
blend=np.clip(blend,0,255).astype(np.uint8)
cv2.imwrite('insp_fill_smooth.png',cv2.resize(blend[420:580,910:1040],None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC))
cv2.imwrite('fill_smooth_full.png',blend)
# grain estimate on smooth dial
g=cv2.cvtColor(M,cv2.COLOR_BGR2GRAY).astype(np.float32)
res=g-cv2.medianBlur(g.astype(np.uint8),3).astype(np.float32)
print('median residual std',res[450:500,980:1020].std(), res[560:600,900:940].std())
