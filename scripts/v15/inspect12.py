
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
g=p.mean(2)
# vertical highpass: subtract vertical gaussian
ky=cv2.getGaussianKernel(21,3)
vblur=cv2.GaussianBlur(g,(1,0),0,sigmaY=3)
vhp=g-vblur
# local std
def lstd(a,sig=4):
    m=cv2.GaussianBlur(a,(0,0),sig)
    m2=cv2.GaussianBlur(a*a,(0,0),sig)
    return np.sqrt(np.clip(m2-m*m,0,None))
s=lstd(vhp,5)
xs=list(range(700,1220,20))
print('x',xs)
for y in [10,40,70,100,130,930,960,1000,1040,1070]:
    print(y,[round(float(s[y,x]),1) for x in xs])
