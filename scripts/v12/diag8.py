import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
low = cv2.GaussianBlur(p, (0,0), 2.4)
lum = low.mean(2)
for y in [912, 920, 930, 940, 950, 970, 1000, 1040, 1070]:
    xs = list(range(700, 1160, 20))
    print(y, ' '.join(f'{lum[y,x]:.0f}' for x in xs))
print('xs', list(range(700,1160,20)))

# top filament location scan: max local peak
print('--- top right filament peaks')
for y in range(20, 145, 10):
    row = p[y].mean(1)
    seg = row[980:1060]
    x = int(np.argmax(seg)+980)
    print(y, 'peak x', x, 'val', round(float(row[x]),1), 'static', round(float(np.load('/workspace/manifest/v12/static.npy')[y,x].mean()),1))
