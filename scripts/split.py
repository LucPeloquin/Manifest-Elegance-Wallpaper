import cv2, numpy as np
M=cv2.imread('master_1920x1080.jpg').astype(np.float32)
B=cv2.imread('background_plate.png').astype(np.float32)
H,W=M.shape[:2]
delta=M-B
hour=np.load('hour_poly_master.npy'); minute=np.load('minute_poly_master.npy')
hm=np.zeros((H,W),np.uint8); mm=np.zeros((H,W),np.uint8)
cv2.fillPoly(hm,[hour],255); cv2.fillPoly(mm,[minute],255)
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
hm=cv2.dilate(hm,k); mm=cv2.dilate(mm,k)
hub=np.zeros((H,W),np.uint8)
cv2.circle(hub,(955,540),21,255,-1)
hour_only=(hm>0)&(mm==0)&(hub==0)
minute_only=(mm>0)&(hub==0)
# overlap belongs to minute
hd=np.zeros_like(delta); md=np.zeros_like(delta)
hd[hour_only]=delta[hour_only]
md[minute_only]=delta[minute_only]
np.save('delta_hour.npy',hd)
np.save('delta_minute.npy',md)
np.save('mask_hour.npy',hour_only.astype(np.uint8)*255)
np.save('mask_minute.npy',minute_only.astype(np.uint8)*255)
def showd(d,name):
    vis=np.clip(d+128,0,255).astype(np.uint8)
    cv2.imwrite(name,cv2.resize(vis[420:580,910:1040],None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST))
showd(hd,'insp_hd.png')
showd(md,'insp_md.png')
# recomposite
rec=np.clip(B+hd+md,0,255).astype(np.uint8)
cv2.imwrite('recomposite_original.png',rec)
print('rec diff',np.abs(rec.astype(float)-M).mean())
cv2.imwrite('insp_rec2.png',cv2.resize(rec[420:580,910:1040],None,fx=4,fy=4))
