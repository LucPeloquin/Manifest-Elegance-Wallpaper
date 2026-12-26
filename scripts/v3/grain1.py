import numpy as np,cv2
from common import *
M,B=load()
H,W=M.shape[:2]
low=cv2.GaussianBlur(M,(0,0),2.5)
hp=M-low
for name in ['d2','d4']:
    mask=np.load(f'mask_{name}.npy')
    fill=cv2.imread(f'bgh_{name}_low.png').astype(np.float32)
    # candidate offsets
    best=None
    offs=[]
    for dy in range(-60,61,2):
        for dx in range(-60,61,2):
            if abs(dy)+abs(dx)<14: continue
            src=np.roll(np.roll(mask,dy,0),dx,1)
            # source pixels must be unmasked and inside dial area
            bad=(src & mask).sum()
            offs.append((bad,dy,dx))
    offs.sort()
    print(name, offs[:8])
