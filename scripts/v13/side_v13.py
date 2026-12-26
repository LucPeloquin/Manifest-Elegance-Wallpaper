
import numpy as np, cv2
frames=[0,40,80,120,160,200]
rows=[]
for i in frames:
    im=cv2.imread(f'/workspace/manifest/v13/seq/f{i:03d}.png')
    t=np.hstack([
        cv2.resize(im[0:150,680:860], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST),
        cv2.resize(im[0:150,1040,1220] if False else im[0:150,1040:1220], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST),
        cv2.resize(im[920:1070,680:860], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST),
        cv2.resize(im[920:1070,1040:1220], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST),
    ])
    cv2.putText(t, str(i), (8,26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    rows.append(t)
cv2.imwrite('/workspace/manifest/v13/side_crops.png', np.vstack(rows))

# amplified diff of dark sides vs frame 0
f0=cv2.imread('/workspace/manifest/v13/seq/f000.png').astype(np.int16)
panels=[]
for i in [80,120,160]:
    fr=cv2.imread(f'/workspace/manifest/v13/seq/f{i:03d}.png').astype(np.int16)
    d=np.abs(fr-f0).mean(2)
    def amp(y0,y1,x0,x1):
        c=np.clip(d[y0:y1,x0:x1]*10,0,255).astype(np.uint8)
        return cv2.cvtColor(cv2.resize(c,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    panels.append(np.hstack([amp(0,150,680,860), amp(0,150,1040,1220), amp(920,1070,680,860), amp(920,1070,1040,1220)]))
cv2.imwrite('/workspace/manifest/v13/side_diff.png', np.vstack(panels))
print('ok')
