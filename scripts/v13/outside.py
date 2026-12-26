
import numpy as np, cv2
v10=cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.int16)
H,W=v10.shape[:2]
mask=np.ones((H,W), bool)
mask[0:160,730:1190]=False
mask[900:1080,730:1190]=False
for i in [120,150,180]:
    fr=cv2.imread(f'/workspace/manifest/v13/seq/f{i:03d}.png').astype(np.int16)
    diff=np.abs(fr-v10).max(2)
    ys,xs=np.where(mask & (diff>0))
    print(i, 'n', len(xs), 'y', ys.min(), ys.max(), 'x', xs.min(), xs.max(), 'max', int(diff[ys,xs].max()))
    # histogram of x
    print('  x unique range sample', sorted(set(xs.tolist()))[:8], '...', sorted(set(xs.tolist()))[-8:])
    print('  y unique', sorted(set(ys.tolist()))[:12], '...', sorted(set(ys.tolist()))[-6:])
