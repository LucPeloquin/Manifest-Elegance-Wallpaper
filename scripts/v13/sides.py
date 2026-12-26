
import numpy as np, cv2
g=np.load('/workspace/manifest/v12/glow_hp.npy').astype(np.float32)
p=cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
f0=cv2.imread('/workspace/manifest/v12/seq/f000.png').astype(np.float32)
f148=cv2.imread('/workspace/manifest/v12/seq/f148.png').astype(np.float32)

def amp(img,y0,y1,x0,x1,gain=6,off=0):
    c=img[y0:y1,x0:x1]
    if c.ndim==3: c=c.mean(2)
    v=np.clip(c*gain+off,0,255).astype(np.uint8)
    return cv2.cvtColor(cv2.resize(v,None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)

rows=[]
for y0,y1 in [(0,150),(920,1080)]:
    # left side glow, right side glow, and source diffs
    d=(f148-f0)
    rows.append(np.hstack([
        amp(g,y0,y1,750,880,10,128),
        amp(g,y0,y1,1020,1140,10,128),
        amp(d,y0,y1,700,880,8,128),
        amp(d,y0,y1,1020,1220,8,128),
    ]))
cv2.imwrite('/workspace/manifest/v13/sides.png', np.vstack(rows))
print('ok')
