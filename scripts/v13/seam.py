
import numpy as np, cv2
src=[cv2.imread(f'/workspace/manifest/v13/seq/f{i:03d}.png').astype(np.int16) for i in range(240)]
steps=[]
maxes=[]
for i in range(240):
    d=np.abs(src[(i+1)%240]-src[i])
    steps.append(float(d.mean()))
    maxes.append(int(d.max()))
print('seam mean', round(steps[-1],4), 'seam max', maxes[-1])
print('median step mean', round(float(np.median(steps)),4), 'max of step means', round(max(steps),4))
print('median step max', int(np.median(maxes)), 'max step max', max(maxes))
print('step maxes', maxes)
