import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
low = cv2.GaussianBlur(p, (0,0), 2.4)
hp = p - low
kx = cv2.getGaussianKernel(3, 0.7)
ky = cv2.getGaussianKernel(41, 8.0)
coh = cv2.sepFilter2D(hp, -1, kx, ky)
glow = np.load('/workspace/manifest/v12/glow.npy')
for y in [60, 100, 130]:
    print('y', y)
    for name, img in [('p', p), ('low', low), ('hp', hp), ('coh', coh), ('glow', glow)]:
        print(name, ' '.join(f'{x}:{img[y,x].mean():.0f}' for x in range(988, 1016, 2)))
