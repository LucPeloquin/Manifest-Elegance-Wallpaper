import cv2, numpy as np
M=cv2.imread('master_1920x1080.jpg')
F=cv2.imread('fill_smooth_full.png')
H,W=M.shape[:2]
hour=np.load('hour_poly_master.npy'); minute=np.load('minute_poly_master.npy')
hm=np.zeros((H,W),np.uint8); mm=np.zeros((H,W),np.uint8)
cv2.fillPoly(hm,[hour],255); cv2.fillPoly(mm,[minute],255)
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
rem=cv2.bitwise_or(cv2.dilate(hm,k),cv2.dilate(mm,k))
# grain: highpass of original, but original has hands. Use highpass and replace hand area grain with shuffled nearby grain
Mf=M.astype(np.float32)
low=cv2.GaussianBlur(Mf,(0,0),1.0)
hp=Mf-low
# sample grain from dial regions
dial_samples=[]
regions=[(450,500,990,1030),(560,610,900,940),(500,540,990,1030),(470,510,900,925)]
grains=[]
for y0,y1,x0,x1 in regions:
    grains.append(hp[y0:y1,x0:x1].reshape(-1,3))
G=np.concatenate(grains,0)
print('grain std',G.std(0), 'n',len(G))
rng=np.random.default_rng(3)
idx=rng.integers(0,len(G),size=(H,W))
noise=G[idx]
out=F.astype(np.float32).copy()
out[rem>0]=out[rem>0]+noise[rem>0]
out=np.clip(out,0,255).astype(np.uint8)
# paste hub and pin back from master
hub=np.zeros((H,W),np.uint8)
cv2.circle(hub,(955,540),23,255,-1)
# feather
hf=cv2.GaussianBlur(hub.astype(np.float32)/255,(0,0),1.2)[:,:,None]
out=np.clip(out.astype(np.float32)*(1-hf)+Mf*hf,0,255).astype(np.uint8)
cv2.imwrite('background_plate.png',out)
cv2.imwrite('insp_bg_grain.png',cv2.resize(out[420:580,910:1040],None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC))
