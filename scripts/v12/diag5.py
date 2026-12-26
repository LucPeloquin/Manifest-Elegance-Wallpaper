import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
lum = p.mean(2)
# contrast of row 36 vs rows 32 and 40, smoothed horizontally
c = lum[36] - 0.5*(lum[32]+lum[40])
cs = np.convolve(c, np.ones(9)/9, mode='same')
for x in range(700, 1300, 10):
    print(x, round(float(cs[x]),1), 'lum', round(float(lum[36,x]),1))
cv2.imwrite('/workspace/manifest/v12/line_crop.png', cv2.resize(p[20:55, 850:1300].astype(np.uint8), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
