import numpy as np, cv2
from scipy import sparse
from scipy.sparse.linalg import spsolve
PIV = np.array([955.2, 539.8])

def load():
    M=cv2.imread('../master_1920x1080.jpg').astype(np.float32)
    B=cv2.imread('../v2/background_plate.png').astype(np.float32)
    return M,B

def harmonic(img, mask, fixed_ok):
    """Laplace fill of img (H,W,C) inside mask; boundary values from img where fixed_ok."""
    H,W=mask.shape
    idx=-np.ones((H,W),np.int64)
    ys,xs=np.nonzero(mask)
    idx[ys,xs]=np.arange(len(ys))
    n=len(ys)
    rows=[];cols=[];vals=[]
    out=img.copy()
    rhs=np.zeros((n,img.shape[2]),np.float64)
    diag=np.zeros(n)
    for dy,dx in [(-1,0),(1,0),(0,-1),(0,1)]:
        ny=ys+dy; nx=xs+dx
        ok=(ny>=0)&(ny<H)&(nx>=0)&(nx<W)
        for k in np.nonzero(ok)[0]:
            y2,x2=ny[k],nx[k]
            diag[k]+=1
            if mask[y2,x2]:
                rows.append(k);cols.append(idx[y2,x2]);vals.append(-1)
            else:
                rhs[k]+=img[y2,x2]
    rows+=list(range(n));cols+=list(range(n));vals+=list(diag)
    A=sparse.csr_matrix((vals,(rows,cols)),shape=(n,n))
    for c in range(img.shape[2]):
        sol=spsolve(A,rhs[:,c])
        out[ys,xs,c]=sol
    return out
