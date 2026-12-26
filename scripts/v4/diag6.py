import numpy as np,cv2
exec(open('diag3.py').read().split('hub_a=')[0])
def rotate(img, deg_cw):
    R=cv2.getRotationMatrix2D(tuple(PIV), -deg_cw, 1.0)
    return cv2.warpAffine(img, R, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
def ov(dst,color,a): return color*a[:,:,None]+dst*(1-a[:,:,None])
ang=270
o=ov(B.copy(),rotate(Fh,ang),rotate(hour_a,ang))
y0,y1,x0,x1=510,575,855,960
s=6
c=cv2.resize(np.clip(o[y0:y1,x0:x1],0,255).astype(np.uint8),None,fx=s,fy=s,interpolation=cv2.INTER_NEAREST)
for x in range(x0,x1,5):
  xx=(x-x0)*s; cv2.line(c,(xx,0),(xx,c.shape[0]),(0,255,0),1); cv2.putText(c,str(x),(xx+1,12),cv2.FONT_HERSHEY_SIMPLEX,0.3,(0,255,255),1)
for y in range(y0,y1,5):
  yy=(y-y0)*s; cv2.line(c,(0,yy),(c.shape[1],yy),(0,255,0),1); cv2.putText(c,str(y),(2,yy+10),cv2.FONT_HERSHEY_SIMPLEX,0.3,(0,255,255),1)
cv2.imwrite('d6.png',c)
