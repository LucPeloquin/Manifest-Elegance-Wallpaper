
import numpy as np, cv2
g=np.load('/workspace/manifest/v12/glow_hp.npy').astype(np.float32)
h=cv2.GaussianBlur(g,(0,0),sigmaX=3.0,sigmaY=0.6)
r=g-h
def view(a,y0,y1,x0,x1,gain,off):
    c=np.clip(a[y0:y1,x0:x1].mean(2)*gain+off,0,255).astype(np.uint8)
    return cv2.cvtColor(cv2.resize(c,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
rows=[]
for y0,y1 in [(0,150),(920,1080)]:
    rows.append(np.hstack([view(g,y0,y1,740,1140,2,10), view(h,y0,y1,740,1140,2,10), view(r,y0,y1,740,1140,12,128)]))
cv2.imwrite('/workspace/manifest/v13/hresid.png', np.vstack(rows))
print('resid side', float(r[5:140,760:850].std()), 'resid core', float(r[5:140,900:1010].std()))
