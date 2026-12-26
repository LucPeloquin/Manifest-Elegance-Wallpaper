import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
glow = np.load('/workspace/manifest/v12/glow.npy')
static = np.load('/workspace/manifest/v12/static.npy')
lum = p.mean(2)
print('top rows mean lum x900-1000 and x1180-1240')
for y in range(0, 30):
    print(y, 'beam', round(float(lum[y,900:1000].mean()),1), 'right', round(float(lum[y,1180:1280].mean()),1), 'glow', round(float(glow[y,900:1000].mean()),1), 'static', round(float(static[y,900:1000].mean()),1))

# filament ghost: look at static contrast
print('static min/max top', float(static[0:150,780:1140].min()), float(static[0:150,780:1140].max()))
print('glow negative fraction top', float((glow[0:150,780:1140].mean(2) < -4).mean()))
