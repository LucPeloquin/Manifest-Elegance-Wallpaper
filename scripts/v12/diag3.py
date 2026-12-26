import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
static = np.load('/workspace/manifest/v12/static.npy')
glow = np.load('/workspace/manifest/v12/glow.npy')

# horizontal line location: max lum on right side
lum = p.mean(2)
for y in range(28, 46):
    print('y', y, 'right', round(float(lum[y,1160:1400].mean()),1), 'left', round(float(lum[y,500:700].mean()),1), 'beam', round(float(lum[y,900:1020].mean()),1))

# filament: find bright thin structure on right of top beam
# compare static vs local background
print('--- static row profile y=80')
print(' '.join(f'{x}:{static[80,x].mean():.0f}' for x in range(820, 1120, 8)))
print('--- p row profile y=80')
print(' '.join(f'{x}:{p[80,x].mean():.0f}' for x in range(820, 1120, 8)))
print('--- glow row y=80')
print(' '.join(f'{x}:{glow[80,x].mean():.0f}' for x in range(820, 1120, 8)))
