
import numpy as np, cv2
g=np.load('/workspace/manifest/v12/glow_hp.npy')
s=np.load('/workspace/manifest/v12/static.npy')
p=cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
gm=g.mean(2)
hp=gm-cv2.GaussianBlur(gm,(0,0),2.0)
shp=s.mean(2)-cv2.GaussianBlur(s.mean(2),(0,0),2.0)
def view(a,y0,y1,x0,x1,gain):
    c=np.clip(a[y0:y1,x0:x1]*gain+128,0,255).astype(np.uint8)
    return cv2.cvtColor(cv2.resize(c,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
rows=[]
for y0,y1 in [(0,150),(920,1080)]:
    rows.append(np.hstack([
        view(hp,y0,y1,740,1140,8),
        view(shp,y0,y1,740,1140,4),
        cv2.resize(np.clip(p[y0:y1,740:1140],0,255).astype(np.uint8),None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)
    ]))
cv2.imwrite('/workspace/manifest/v13/glow_hp_detail.png', np.vstack(rows))
print('glow hp std', float(hp[0:140,760:860].std()), float(hp[0:140,1050:1130].std()))
print('glow hp std core', float(hp[0:140,900:1000].std()))
