import cv2, numpy as np
M=cv2.imread('master_1920x1080.jpg')
H,W=M.shape[:2]
hour=np.load('hour_poly_master.npy')
minute=np.load('minute_poly_master.npy')
hm=np.zeros((H,W),np.uint8); mm=np.zeros((H,W),np.uint8)
cv2.fillPoly(hm,[hour],255); cv2.fillPoly(mm,[minute],255)
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
hm=cv2.dilate(hm,k); mm=cv2.dilate(mm,k)
rem=cv2.bitwise_or(hm,mm)
dial=np.zeros((H,W),np.uint8)
dial_poly=np.array([
 [905,455],[930,430],[1005,430],[1035,455],[1038,560],[1020,600],
 [1000,615],[990,640],[930,640],[915,610],[900,590],[898,500]
],np.int32)
cv2.fillPoly(dial,[dial_poly],255)
valid=(dial>0)&(rem==0)
valid=cv2.erode(valid.astype(np.uint8),np.ones((3,3),np.uint8))>0
smooth=cv2.bilateralFilter(M,9,30,7).astype(np.float32)
slope=-0.926
v=np.array([1.0,slope]); v/=np.linalg.norm(v)
out=M.astype(np.float32).copy()
ys,xs=np.where(rem>0)
for y,x in zip(ys,xs):
    samples=[]
    for sign in (1,-1):
        acc=[]; 
        found=None
        for t in range(1,90):
            xx=x+sign*t*v[0]; yy=y+sign*t*v[1]
            xi,yi=int(round(xx)),int(round(yy))
            if xi<1 or yi<1 or xi>=W-1 or yi>=H-1: break
            if valid[yi,xi]:
                if found is None: found=t
                # collect a few samples along direction after first hit
                acc.append(smooth[yi,xi])
                if len(acc)>=4: break
        if found is not None:
            samples.append((found,np.mean(acc,axis=0)))
    if len(samples)==2:
        (t1,c1),(t2,c2)=samples
        out[y,x]=(t2*c1+t1*c2)/(t1+t2)
    elif len(samples)==1:
        out[y,x]=samples[0][1]
out=np.clip(out,0,255).astype(np.uint8)
# add grain from nearby dial
gray=cv2.cvtColor(M,cv2.COLOR_BGR2GRAY).astype(np.float32)
grain=gray-cv2.GaussianBlur(gray,(0,0),1.2)
# estimate grain std in valid
print('grain std',grain[valid].std())
rng=np.random.default_rng(1)
noise=rng.normal(0,grain[valid].std(),(H,W)).astype(np.float32)
outf=out.astype(np.float32)
for c in range(3):
    ch=outf[:,:,c]
    ch[rem>0]=ch[rem>0]+noise[rem>0]
    outf[:,:,c]=ch
out2=np.clip(outf,0,255).astype(np.uint8)
cv2.imwrite('insp_fill_dir2.png',cv2.resize(out[420:580,910:1040],None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC))
cv2.imwrite('insp_fill_dir2g.png',cv2.resize(out2[420:580,910:1040],None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC))
cv2.imwrite('fill_dir2_full.png',out2)
