import cv2, numpy as np
p10 = cv2.imread('/workspace/manifest/v10/background_plate.png').astype(np.float32)
p8 = cv2.imread('/workspace/manifest/v8/background_plate.png').astype(np.float32)
prev = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
print('plate vs preview diff', np.abs(p10-prev).sum(2).max(), (np.abs(p10-prev).sum(2)>3).sum())
ys,xs=np.nonzero(np.abs(p10-prev).sum(2)>3)
print('preview diff bbox', ys.min(), ys.max(), xs.min(), xs.max())
# background level: median of columns far from beams
for y in list(range(0,150,10))+list(range(916,1080,10)):
    row = p8[y]
    warm = row[:,2]-row[:,0]
    lum = row.mean(1)
    bgw = np.median(np.concatenate([warm[600:760], warm[1160:1320]]))
    bgl = np.median(np.concatenate([lum[600:760], lum[1160:1320]]))
    idx = np.nonzero((warm[740:1180]-bgw) > 6)[0]
    idx2 = np.nonzero((warm[740:1180]-bgw) > 15)[0]
    s = f'y{y} bgw {bgw:.0f} bgl {bgl:.0f}'
    if len(idx): s += f' warm>6 x {idx.min()+740}-{idx.max()+740}'
    if len(idx2): s += f' >15 x {idx2.min()+740}-{idx2.max()+740}'
    print(s)
