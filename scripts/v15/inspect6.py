
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
g = p.mean(2)
# detect thin lines: compare to median
med = cv2.medianBlur(p.astype(np.uint8), 7).astype(np.float32).mean(2)
d = g - med
# top right
ys,xs = np.where(np.abs(d[0:200,1050:1400])>8)
print('top features count', len(xs))
if len(xs):
    pts = sorted(zip(ys.tolist(), (xs+1050).tolist()))
    print('sample', pts[::max(1,len(pts)//40)])
# bottom
ys,xs = np.where(np.abs(d[880:1080,600:1400])>8)
print('bot features', len(xs))
if len(xs):
    pts=sorted(zip((ys+880).tolist(),(xs+600).tolist()))
    print('sample', pts[::max(1,len(pts)//50)])
