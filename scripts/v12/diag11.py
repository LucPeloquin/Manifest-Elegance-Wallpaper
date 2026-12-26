import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
static = np.load('/workspace/manifest/v12/static.npy')
# amplify static deviation from local median background
bg = cv2.medianBlur(np.clip(static,0,255).astype(np.uint8), 21).astype(np.float32)
dev = static - bg
cv2.imwrite('/workspace/manifest/v12/static_dev_top.png', cv2.resize(np.clip(dev[0:160,780:1140]*4+128,0,255).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v12/static_dev_bot.png', cv2.resize(np.clip(dev[920:1080,780:1140]*4+128,0,255).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))

# v11 frame comparison crops
f = cv2.imread('/workspace/manifest/v11/frames/f_0060.png')
cv2.imwrite('/workspace/manifest/v12/v11_top_60.png', cv2.resize(f[0:170,680:1240], None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST))
