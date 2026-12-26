import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
static = np.load('/workspace/manifest/v12/static.npy')
glow = np.load('/workspace/manifest/v12/glow.npy')

def prof(img, y, x0, x1, step=4):
    return ' '.join(f'{x}:{img[y,x].mean():.0f}' for x in range(x0, x1, step))

for y in [40, 70, 100, 130]:
    print('TOP y', y)
    print(' p ', prof(p, y, 980, 1100, 4))
    print(' st', prof(static, y, 980, 1100, 4))
    print(' gl', prof(glow, y, 980, 1100, 4))

for y in [960, 1000, 1040]:
    print('BOT y', y)
    print(' p ', prof(p, y, 840, 980, 4))
    print(' st', prof(static, y, 840, 980, 4))
    print(' gl', prof(glow, y, 840, 980, 4))
