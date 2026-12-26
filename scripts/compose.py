import cv2, numpy as np
M=cv2.imread('master_1920x1080.jpg').astype(np.float32)
B=cv2.imread('background_plate.png').astype(np.float32)
H,W=M.shape[:2]
hd=np.load('hd_ext.npy')
md=np.load('md.npy')
piv=(955.2,539.8)

def rot(img, deg_cw):
    R=cv2.getRotationMatrix2D(piv, -deg_cw, 1.0)
    return cv2.warpAffine(img,R,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)

# original recomposite using original deltas without extension, so exact
hd0=np.load('hd.npy')
rec=np.clip(B+hd0+md,0,255).astype(np.uint8)
cv2.imwrite('recomposite_original.png',rec)
print('rec mean abs', np.abs(rec.astype(float)-M).mean())

# 9:00
# hour source ~0, target 270 cw => rotate +270
# minute source ~62, target 0 => rotate -62
hr=rot(hd,270)
mr=rot(md,-62)
prev=np.clip(B+hr+mr,0,255).astype(np.uint8)
cv2.imwrite('preview_rotated_0900.png',prev)

# 10:10
# hour target 305, minute target 60
hr=rot(hd,305)
mr=rot(md,60-62)
prev2=np.clip(B+hr+mr,0,255).astype(np.uint8)
cv2.imwrite('preview_rotated_1010.png',prev2)

# 4:40
hr=rot(hd, 30*4+0.5*40)
mr=rot(md, 6*40-62)
prev3=np.clip(B+hr+mr,0,255).astype(np.uint8)
cv2.imwrite('preview_rotated_0440.png',prev3)
