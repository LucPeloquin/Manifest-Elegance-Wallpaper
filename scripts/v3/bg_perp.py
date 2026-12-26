import numpy as np,cv2
D=cv2.imread('bg_dir_diag.png').astype(np.float32)
mask=np.load('stroke_mask.npy')
H,W=mask.shape

def smooth_rot(img, mask, rot, sigma, axis='h'):
    R=cv2.getRotationMatrix2D((W/2,H/2), rot, 1.0)
    Ir=cv2.warpAffine(img,R,(W,H),flags=cv2.INTER_LINEAR)
    Mr=cv2.warpAffine(mask.astype(np.float32),R,(W,H),flags=cv2.INTER_LINEAR)
    k=int(sigma*6)|1
    if axis=='h':
        blur=cv2.GaussianBlur(Ir,(k,1),sigma)
    else:
        blur=cv2.GaussianBlur(Ir,(1,k),sigma)
    m=np.clip(Mr,0,1)[:,:,None]
    outr=Ir*(1-m)+blur*m
    Rinv=cv2.invertAffineTransform(R)
    out=cv2.warpAffine(outr,Rinv,(W,H),flags=cv2.INTER_LINEAR)
    out[~mask]=img[~mask]
    return out

# perpendicular to (-1,1) is (1,1), angle 45
for s in [1.5,3,5]:
    out=smooth_rot(D,mask,45,s,'h')
    cv2.imwrite(f'z_perp_{s}.png',cv2.resize(np.clip(out[420:630,890:1050],0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))
    cv2.imwrite(f'bg_perp_{s}.png',np.clip(out,0,255).astype(np.uint8))
print('ok')
