
import numpy as np, cv2
g=np.load('/workspace/manifest/v12/glow_hp.npy').astype(np.float32)

# horizontal smoothing candidates
def hblur(img, sigma):
    return cv2.GaussianBlur(img, (0,0), sigmaX=sigma, sigmaY=0.4)

cands={}
for s in [1.5, 2.5, 4.0]:
    cands[f'h{s}']=hblur(g, s)

# bilateral on each channel
bil=np.zeros_like(g)
for c in range(3):
    bil[:,:,c]=cv2.bilateralFilter(g[:,:,c], 9, 12, 4)
cands['bil']=bil

# median horizontal: median along x only via cv2 median is square. use scipy? 
# approximate with horizontal morphological? skip

def view(a,y0,y1,x0,x1,gain=2.2,off=10):
    c=np.clip(a[y0:y1,x0:x1].mean(2)*gain+off,0,255).astype(np.uint8)
    return cv2.cvtColor(cv2.resize(c,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)

rows=[]
for y0,y1 in [(0,150),(920,1080)]:
    row=[view(g,y0,y1,740,1140)]
    for k,v in cands.items():
        row.append(view(v,y0,y1,740,1140))
    rows.append(np.hstack(row))
cv2.imwrite('/workspace/manifest/v13/denoise_cmp.png', np.vstack(rows))
for k,v in cands.items():
    print(k, 'side std', round(float(v[0:140,760:850].std()),2), 'core diff', round(float(np.abs(v-g)[0:140,900:1010].mean()),2))
