import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
# horizontal top-hat on luminance and per channel
k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
th = cv2.morphologyEx(p, cv2.MORPH_TOPHAT, k)
ky = cv2.getGaussianKernel(31, 6).astype(np.float32)
kx = np.array([1.0], np.float32)
coh = cv2.sepFilter2D(th, -1, kx, ky)
cv2.imwrite('/workspace/manifest/v12/tophat_top.png', cv2.resize(np.clip(th[0:160,780:1140]*3,0,255).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v12/tophat_coh_top.png', cv2.resize(np.clip(coh[0:160,780:1140]*4,0,255).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v12/tophat_coh_bot.png', cv2.resize(np.clip(coh[920:1080,780:1140]*4,0,255).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
print('coh side std', float(coh[10:140,560:720].std()), 'th side std', float(th[10:140,560:720].std()))
for y,x in [(60,996),(100,1000),(130,997)]:
    print(y,x,'th', round(float(th[y,x].mean()),1), 'coh', round(float(coh[y,x].mean()),1), 'p', round(float(p[y,x].mean()),1))
