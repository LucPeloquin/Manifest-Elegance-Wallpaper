import sys, os
sys.path.insert(0,'/workspace/manifest/v8'); os.chdir('/workspace/manifest/v8')
import numpy as np, cv2
import render_v8 as V, render_v4b as R
OUT='/workspace/manifest/v16/wallpaper/frames'
plate=cv2.imread('/workspace/manifest/v10/background_plate.png')
R.B=plate.astype(np.float32)
tot=0
for m in range(720):
    p=V.render(*V.angles(m//60,m%60))
    crop=p[400:650,840:1070]
    fn=f'{OUT}/m_{m:03d}.png'
    cv2.imwrite(fn, crop, [cv2.IMWRITE_PNG_COMPRESSION,9])
    tot+=os.path.getsize(fn)
print('frames', len(os.listdir(OUT)), 'bytes', tot)
