import numpy as np,cv2
exec(open('diag3.py').read().split('hub_a=')[0])
def rotate(img, deg_cw):
    R=cv2.getRotationMatrix2D(tuple(PIV), -deg_cw, 1.0)
    return cv2.warpAffine(img, R, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
def ov(dst,color,a): return color*a[:,:,None]+dst*(1-a[:,:,None])
def z(img): return cv2.resize(np.clip(img[490:600,850:970],0,255).astype(np.uint8),None,fx=5,fy=5,interpolation=cv2.INTER_NEAREST)
ang=270
o=ov(B.copy(),rotate(Fh,ang),rotate(hour_a,ang))
a=rotate(hour_a,ang)
c=rotate(Fh,ang)
cv2.imwrite('d4.png',np.hstack([z(o),z(np.repeat((a*255)[:,:,None],3,2)),z(c)]))
