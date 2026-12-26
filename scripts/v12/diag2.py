import numpy as np, cv2
glow = np.load('/workspace/manifest/v12/glow.npy')
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
static = np.load('/workspace/manifest/v12/static.npy')
g = glow.mean(2)
for y in range(0, 150, 2):
    row = g[y, 740:1180]
    print(f'y{y:3d} glow mean {row.mean():6.1f} min {row.min():6.1f} max {row.max():6.1f}  pmean {p[y,740:1180].mean():6.1f}')

# save unscaled crops
cv2.imwrite('/workspace/manifest/v12/glow_top_raw.png', np.clip(glow[0:170,680:1240]+40,0,255).astype(np.uint8))
# highlight negative
neg = np.clip(-glow, 0, None).mean(2)
cv2.imwrite('/workspace/manifest/v12/glow_neg_top.png', cv2.resize(np.clip(neg[0:170,680:1240]*6,0,255).astype(np.uint8), None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v12/static_top_big.png', cv2.resize(np.clip(static[0:155,800:1120],0,255).astype(np.uint8), None, fx=2.2, fy=2.2, interpolation=cv2.INTER_NEAREST))
