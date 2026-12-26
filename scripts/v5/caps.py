import numpy as np, cv2

def filled_outer(alpha, thr=0.35):
    m=(alpha>thr).astype(np.uint8)
    m=cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    cnts,_=cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    f=np.zeros_like(m)
    cv2.drawContours(f,cnts,-1,1,cv2.FILLED)
    return f

def boundary_band(glass, width=3.0):
    # band just inside the glass edge, width px
    dist=cv2.distanceTransform(glass.astype(np.uint8), cv2.DIST_L2, 5)
    band=np.clip(1.0-(dist-0.5)/(width),0,1)
    band[glass==0]=0
    # soften outer side
    return band.astype(np.float32)

def cap_alpha(alpha, glass, width=3.2):
    outer=filled_outer(alpha)
    band=boundary_band(glass,width)
    # only if this hand actually crosses the edge
    outside=((alpha>0.3)&(glass==0)).sum()
    if outside < 8:
        return np.zeros_like(alpha), outside
    cap=band*outer
    return cap.astype(np.float32), outside
