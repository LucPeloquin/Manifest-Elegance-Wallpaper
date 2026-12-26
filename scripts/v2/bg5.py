import numpy as np, cv2
M = cv2.imread('../master_1920x1080.jpg').astype(np.float32)
mask = cv2.imread('hand_removal_mask.png',0) > 0
src = cv2.bilateralFilter(M, 7, 16, 3)

# initialize with directional? use average of src
img = src.copy()
# init masked by blur of known
known = (~mask).astype(np.float32)
for c in range(3):
    num = cv2.GaussianBlur(src[:,:,c]*known, (0,0), 6)
    den = cv2.GaussianBlur(known, (0,0), 6)
    img[:,:,c][mask] = (num/np.maximum(den,1e-6))[mask]

# anisotropic smoothing: strong along (1,-1), weak across
# kernel along direction
k = np.zeros((9,9), np.float32)
for t in range(-4,5):
    # direction (1,-1): x+ t, y- t
    x=4+t; y=4-t
    k[y,x]=1
k/=k.sum()

for i in range(400):
    sm = cv2.filter2D(img, -1, k)
    img[mask]=sm[mask]
    img[~mask]=src[~mask]

img[~mask]=M[~mask]
cv2.imwrite('bg_aniso.png', np.clip(img,0,255).astype(np.uint8))

def clahe_zoom(img, name):
    c=np.clip(img[430:565,920:1040],0,255).astype(np.uint8)
    lab=cv2.cvtColor(c,cv2.COLOR_BGR2LAB)
    lab[:,:,0]=cv2.createCLAHE(2.5,(8,8)).apply(lab[:,:,0])
    cv2.imwrite(name, cv2.resize(cv2.cvtColor(lab,cv2.COLOR_LAB2BGR),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))
clahe_zoom(img,'z_bg_aniso.png')
