
import numpy as np, cv2
g=np.load('/workspace/manifest/v12/glow_hp.npy').astype(np.float32)
p=cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)

# vertical coherent component: blur strongly along y, lightly along x
ky=cv2.getGaussianKernel(61, 12).astype(np.float32)
kx=cv2.getGaussianKernel(3, 0.6).astype(np.float32)
coh=cv2.sepFilter2D(g, -1, kx, ky)
resid=g-coh

def view(a,y0,y1,x0,x1,gain,off=128):
    c=np.clip(a[y0:y1,x0:x1].mean(2)*gain+off,0,255).astype(np.uint8)
    return cv2.cvtColor(cv2.resize(c,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)

rows=[]
for y0,y1 in [(0,150),(920,1080)]:
    rows.append(np.hstack([
        view(g,y0,y1,740,1140,2,20),
        view(coh,y0,y1,740,1140,2,20),
        view(resid,y0,y1,740,1140,10,128),
    ]))
cv2.imwrite('/workspace/manifest/v13/clean_split.png', np.vstack(rows))
print('resid std sides top', float(resid[0:140,770:860].std()), float(resid[0:140,1050:1130].std()))
print('resid std core top', float(resid[0:140,900:1000].std()))
print('g std sides', float(g[0:140,770:860].std()))
