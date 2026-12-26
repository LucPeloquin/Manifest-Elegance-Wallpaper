import numpy as np, cv2
from caps import filled_outer

def glass_edge_distance(glass):
    return cv2.distanceTransform(glass.astype(np.uint8), cv2.DIST_L2, 5)

def cap_alpha(alpha, glass, width=2.6, dist=None):
    outer=filled_outer(alpha)
    if dist is None:
        dist=glass_edge_distance(glass)
    outside=((alpha>0.3)&(glass==0)).sum()
    if outside < 8:
        return np.zeros_like(alpha), outside
    # stroke centered just inside the edge
    d=dist-1.3
    band=np.clip(1.0-np.abs(d)/(width/2),0,1).astype(np.float32)
    band[glass==0]=0
    cap=band*(outer>0)
    # keep only the crossing: outer must actually reach the edge
    return cap.astype(np.float32), outside
