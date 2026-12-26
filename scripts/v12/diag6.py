import numpy as np, cv2
glow = np.load('/workspace/manifest/v12/glow.npy')
g = glow.mean(2)
ys, xs = np.nonzero(g < -12)
print('neg count', len(ys))
if len(ys):
    print('bbox', ys.min(), ys.max(), xs.min(), xs.max())
    # histogram by y
    for y in range(0,1080,10):
        c = int(((g[y:y+10] < -12)).sum())
        if c:
            xx = np.nonzero(g[y:y+10] < -12)[1]
            print('y', y, 'count', c, 'x', xx.min(), xx.max(), 'min', round(float(g[y:y+10].min()),1))
