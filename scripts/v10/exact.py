
import cv2, numpy as np
v8=cv2.imread('/workspace/manifest/v8/background_plate.png').astype(int)
v10=cv2.imread('/workspace/manifest/v10/background_plate.png').astype(int)
d=np.abs(v8-v10).sum(2)
mask=np.ones(d.shape,bool)
mask[:155,800:1110]=False
mask[912:,820:1110]=False
print('outside max', int(d[mask].max()), 'count>0', int((d[mask]>0).sum()))
print('bracelet band y155..911 max', int(d[155:912].max()), 'count>0', int((d[155:912]>0).sum()))
