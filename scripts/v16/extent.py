import sys, os
sys.path.insert(0,'/workspace/manifest/v8'); os.chdir('/workspace/manifest/v8')
import numpy as np, cv2
import render_v8 as V, render_v4b as R
plate=cv2.imread('/workspace/manifest/v10/background_plate.png')
R.B=plate.astype(np.float32)
B8=plate.astype(int)
union=np.zeros(B8.shape[:2],bool)
maxout=0
for m in range(720):
    p=V.render(*V.angles(m//60,m%60)).astype(int)
    d=(np.abs(p-B8).sum(2)>0)
    union|=d
ys,xs=np.nonzero(union)
print('union of hand pixels over 720 renders: y',ys.min(),ys.max(),'x',xs.min(),xs.max())
out=union.copy(); out[400:650,840:1070]=False
print('hand pixels outside crop:', int(out.sum()))
# distance of hand pixels to crop boundary: min margin
print('margins: top',ys.min()-400,'bottom',649-ys.max(),'left',xs.min()-840,'right',1069-xs.max())
# check v10 preview_0440 reproduction
p=V.render(*V.angles(4,40))
print('rerender 0440 == v10 preview_0440:', np.array_equal(p, cv2.imread('/workspace/manifest/v10/preview_0440.png')))
# webp lossiness
w=cv2.imread('../v8/preview_frames/m_280.webp').astype(int)
p=V.render(*V.angles(4,40)).astype(int)[400:650,840:1070]
dd=np.abs(w-p); print('webp m_280 vs lossless crop: max',dd.max(),'mean',dd.mean().round(3),'px changed',int((dd.sum(2)>0).sum()))
# check webp index convention: m_280 should be 4:40
