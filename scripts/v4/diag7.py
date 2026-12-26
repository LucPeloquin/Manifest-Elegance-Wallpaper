import numpy as np,cv2
exec(open('diag3.py').read().split('hub_a=')[0])
def rotate(img, deg_cw):
    R=cv2.getRotationMatrix2D(tuple(PIV), -deg_cw, 1.0)
    return cv2.warpAffine(img, R, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
def ov(dst,color,a): return color*a[:,:,None]+dst*(1-a[:,:,None])
def z(img): return cv2.resize(np.clip(img[400:640,850:1060],0,255).astype(np.uint8),None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
hub_a=np.clip((19.6-rad)/1.4,0,1).astype(np.float32)
rows=[]
for name,hh,mm in [('0440',140,240),('0735',227.5,210),('0900',270,0),('1010',305,60)]:
    ps=[]
    o=ov(B.copy(),rotate(Fh_rep,hh),rotate(hour_a,hh)); o=ov(o,M,hub_a); ps.append(z(o))
    o=ov(B.copy(),rotate(Fm,mm-61.5),rotate(min_a,mm-61.5)); o=ov(o,M,hub_a); ps.append(z(o))
    rows.append(np.hstack(ps))
cv2.imwrite('diag7.png',np.vstack(rows))
# hour sprite unrotated colors, big
def zz(img): return cv2.resize(np.clip(img[430:560,925:985],0,255).astype(np.uint8),None,fx=5,fy=5,interpolation=cv2.INTER_NEAREST)
gray=np.full_like(M,60)
cv2.imwrite('diag7_spr.png',np.hstack([zz(M),zz(Fh_rep*ha[:,:,None]+gray*(1-ha[:,:,None])),zz(M*ha[:,:,None]+gray*(1-ha[:,:,None]))]))
