import numpy as np,cv2
exec(open('diag3.py').read().split('hub_a=')[0])
def rotate(img, deg_cw):
    R=cv2.getRotationMatrix2D(tuple(PIV), -deg_cw, 1.0)
    return cv2.warpAffine(img, R, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
ang=270
a=rotate(hour_a,ang); c=rotate(Fh,ang)
for y in range(525,572,3):
    print('y',y)
    print(' a', ' '.join('%3d'%(a[y,x]*100) for x in range(870,950,2)))
    print(' c', ' '.join('%3d'%c[y,x].mean() for x in range(870,950,2)))
    print(' B', ' '.join('%3d'%B[y,x].mean() for x in range(870,950,2)))
print('x', ' '.join('%3d'%x for x in range(870,950,2)))
