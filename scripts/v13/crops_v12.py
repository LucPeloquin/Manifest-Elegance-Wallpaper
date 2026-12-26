
import numpy as np, cv2
p=cv2.imread('/workspace/manifest/v10/preview_0440.png')
f0=cv2.imread('/workspace/manifest/v12/seq/f000.png')
f148=cv2.imread('/workspace/manifest/v12/seq/f148.png')
f60=cv2.imread('/workspace/manifest/v12/seq/f060.png')

def up(img,y0,y1,x0,x1,sc=2):
    c=img[y0:y1,x0:x1]
    return cv2.resize(c,None,fx=sc,fy=sc,interpolation=cv2.INTER_NEAREST)

# top beam crops: v10, v12 f0, v12 extreme
top=np.hstack([up(p,0,155,720,1180), up(f0,0,155,720,1180), up(f148,0,155,720,1180)])
bot=np.hstack([up(p,910,1080,720,1180), up(f0,910,1080,720,1180), up(f148,910,1080,720,1180)])
cv2.imwrite('/workspace/manifest/v13/v12_f0_vs_v10.png', np.vstack([top,bot]))

# amplified difference of dark side regions between frames, to see grain motion
def ampdiff(a,b,y0,y1,x0,x1,gain=12):
    d=np.abs(a[y0:y1,x0:x1].astype(np.int16)-b[y0:y1,x0:x1].astype(np.int16)).mean(2)
    return cv2.resize(np.clip(d*gain,0,255).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)

panels=[]
for (y0,y1) in [(0,150),(920,1080)]:
    row=[]
    for x0,x1 in [(700,860),(1040,1200)]:
        row.append(cv2.cvtColor(ampdiff(f148,f0,y0,y1,x0,x1), cv2.COLOR_GRAY2BGR))
        row.append(cv2.resize(f0[y0:y1,x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    panels.append(np.hstack(row))
cv2.imwrite('/workspace/manifest/v13/v12_side_diff.png', np.vstack(panels))
print('wrote')
