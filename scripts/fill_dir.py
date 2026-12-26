import cv2, numpy as np
M=cv2.imread('master_1920x1080.jpg')
H,W=M.shape[:2]
hour=np.load('hour_poly_master.npy')
minute=np.load('minute_poly_master.npy')
hm=np.zeros((H,W),np.uint8); mm=np.zeros((H,W),np.uint8)
cv2.fillPoly(hm,[hour],255); cv2.fillPoly(mm,[minute],255)
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
hm=cv2.dilate(hm,k,iterations=1); mm=cv2.dilate(mm,k,iterations=1)
hands=cv2.bitwise_or(hm,mm)
# also remove hub? we'll inpaint hands including area around hub except pin later
rem=hands.copy()

# valid source: inside dial, not hands, not too close to hands
dial=np.zeros((H,W),np.uint8)
# polygon of inner dial
dial_poly=np.array([
 [905,455],[930,430],[1005,430],[1035,455],[1038,560],[1020,600],
 [1000,615],[990,640],[930,640],[915,610],[900,590],[898,500]
],np.int32)
cv2.fillPoly(dial,[dial_poly],255)
valid=(dial>0)&(rem==0)
# erode valid away from hands
valid=cv2.erode(valid.astype(np.uint8),np.ones((3,3),np.uint8))>0

slope=-0.926
v=np.array([1.0,slope]); v/=np.linalg.norm(v)

src=M.astype(np.float32)
out=src.copy()
ys,xs=np.where(rem>0)
print('to fill',len(xs))
for y,x in zip(ys,xs):
    samples=[]
    for sign in (1,-1):
        for t in range(1,80):
            xx=int(round(x+sign*t*v[0]))
            yy=int(round(y+sign*t*v[1]))
            if xx<0 or yy<0 or xx>=W or yy>=H: break
            if valid[yy,xx]:
                samples.append((t,src[yy,xx]))
                break
    if len(samples)==2:
        (t1,c1),(t2,c2)=samples
        w1=t2/(t1+t2); w2=t1/(t1+t2)
        out[y,x]=w1*c1+w2*c2
    elif len(samples)==1:
        out[y,x]=samples[0][1]
    else:
        out[y,x]=src[y,x]
out=np.clip(out,0,255).astype(np.uint8)
cv2.imwrite('insp_fill_dir.png',cv2.resize(out[420:580,910:1040],None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC))
cv2.imwrite('fill_dir_full.png',out)
cv2.imwrite('insp_valid.png',cv2.resize((valid.astype(np.uint8)*255)[420:580,910:1040],None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST))
