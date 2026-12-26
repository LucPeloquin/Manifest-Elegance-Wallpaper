
import cv2, numpy as np
v8=cv2.imread('/workspace/manifest/v8/background_plate.png')
rt=cv2.cvtColor(cv2.cvtColor(v8,cv2.COLOR_BGR2HSV),cv2.COLOR_HSV2BGR)
d=np.abs(v8.astype(int)-rt.astype(int)).sum(2)
print('roundtrip max', d.max(), 'mean', d.mean(), 'count>0', int((d>0).sum()))
v10=cv2.imread('/workspace/manifest/v10/background_plate.png')
d2=np.abs(rt.astype(int)-v10.astype(int)).sum(2)
mask=np.ones(d2.shape,bool)
mask[:155,800:1110]=False
mask[912:,820:1110]=False
print('vs roundtrip outside beams max', int(d2[mask].max()), 'count>0', int((d2[mask]>0).sum()))
