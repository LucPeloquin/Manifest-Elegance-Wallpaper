import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
low = cv2.GaussianBlur(p, (0,0), 1.6)
hp = p - low
print('hp at filament')
kx = np.array([1.0], np.float32)
for sigy, ky in [(2, 9), (3, 15), (5, 25), (8, 41)]:
    coh = cv2.sepFilter2D(hp, -1, kx, cv2.getGaussianKernel(ky, sigy).astype(np.float32))
    vals = []
    for y,x in [(60,996),(100,1000),(130,996),(120,998)]:
        vals.append(f'({y},{x}) hp {hp[y,x].mean():.1f} coh {coh[y,x].mean():.1f}')
    side = coh[10:140,560:720].std()
    print('sigy', sigy, 'side coh std', round(float(side),2), ' | ', ' ; '.join(vals))

lum = p.mean(2)
for y in range(40, 145, 5):
    seg = lum[y, 980:1020]
    x = int(np.argmax(seg)+980)
    print('peak', y, x, round(float(seg.max()),1))
