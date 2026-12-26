
import numpy as np
g=np.load('/workspace/manifest/v12/glow_hp.npy').astype(np.float32)
gm=np.abs(g).mean(2)
for y in [0,20,60,100,140,930,980,1030,1070]:
    row=gm[y]
    nz=np.where(row>0.4)[0]
    print(y, 'nz', (int(nz.min()), int(nz.max())) if len(nz) else None, 'edge vals', round(float(row[760]),2), round(float(row[1135]),2), 'max', round(float(row.max()),1))
