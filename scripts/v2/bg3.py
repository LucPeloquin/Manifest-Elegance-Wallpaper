import numpy as np, cv2
M = cv2.imread('../master_1920x1080.jpg').astype(np.float32)
mask = cv2.imread('hand_removal_mask.png',0) > 0
H,W = mask.shape
# edge-preserving smooth source so samples are stable, keep reflection edge
src = cv2.bilateralFilter(M, 7, 18, 3)

def directional_fill(img, mask, direction, max_steps=90):
    d = np.array(direction, np.float32)
    d /= np.linalg.norm(d)
    out = img.copy()
    ys, xs = np.nonzero(mask)
    for y,x in zip(ys, xs):
        samples=[]
        for sign in (1,-1):
            found=None
            for s in np.arange(0.5, max_steps, 0.5):
                xx=x+sign*d[0]*s; yy=y+sign*d[1]*s
                ix,iy=int(round(xx)),int(round(yy))
                if ix<1 or iy<1 or ix>=W-1 or iy>=H-1:
                    break
                if not mask[iy,ix]:
                    col=cv2.getRectSubPix(img,(1,1),(float(xx),float(yy)))[0,0]
                    found=(s,col)
                    break
            samples.append(found)
        a,b=samples
        if a and b:
            out[y,x]=(a[1]*b[0]+b[1]*a[0])/(a[0]+b[0])
        elif a:
            out[y,x]=a[1]
        elif b:
            out[y,x]=b[1]
    return out

bg = directional_fill(src, mask, (1,-1))
# restore original outside mask
bg[~mask]=M[~mask]
cv2.imwrite('bg_dir_bilat.png', np.clip(bg,0,255).astype(np.uint8))

def clahe_zoom(img, name):
    c=np.clip(img[430:565,920:1040],0,255).astype(np.uint8)
    lab=cv2.cvtColor(c,cv2.COLOR_BGR2LAB)
    lab[:,:,0]=cv2.createCLAHE(2.5,(8,8)).apply(lab[:,:,0])
    cv2.imwrite(name, cv2.resize(cv2.cvtColor(lab,cv2.COLOR_LAB2BGR),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))
clahe_zoom(bg,'z_bg_dir_bilat.png')
