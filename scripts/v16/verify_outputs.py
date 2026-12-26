import numpy as np, cv2
W='wallpaper'
plate=cv2.imread(f'{W}/background_plate.png').astype(int)
v10=cv2.imread('../v10/background_plate.png').astype(int)
print('wallpaper background == v10 plate:', np.array_equal(plate,v10))
def comp(i):
    fr=cv2.imread(f'{W}/frames/m_{i:03d}.png').astype(int)
    out=plate.copy(); out[400:650,840:1070]=fr; return out
outside=np.ones(plate.shape[:2],bool); outside[400:650,840:1070]=False
worst=0; bad=0; ring=0
for i in range(720):
    c=comp(i)
    d=np.abs(c-v10).sum(2)
    n=int((d[outside]>0).sum()); bad+=n; worst=max(worst,int(d[outside].max()))
    # boundary ring: pixels just inside the crop edge vs plate
    m=np.zeros_like(outside); m[400:650,840:1070]=True
    inner=m.copy(); inner[402:648,842:1068]=False
    ring=max(ring,int(d[inner].max()))
print('all 720 composites: pixels outside crop differing from v10 plate:', bad, 'max abs diff outside:', worst)
print('max abs diff on the 2px inner border ring of the crop across 720:', ring)
c=comp(4*60+40)
p10=cv2.imread('../v10/preview_0440.png').astype(int)
d=np.abs(c-p10)
print('4:40 composite vs v10 preview_0440: identical', np.array_equal(c,p10), 'max', d.max(), 'mean', d.mean(), 'changed px', int((d.sum(2)>0).sum()))
# webp-based composite for comparison
w=plate.copy(); w[400:650,840:1070]=cv2.imread('../v8/preview_frames/m_280.png').astype(int) if False else cv2.imread('../v8/preview_frames/m_280.webp').astype(int)
d=np.abs(w-p10); print('v8 webp m_280 pasted on v10 plate vs v10 0440: max',d.max(),'mean %.4f'%d.mean(),'changed px',int((d.sum(2)>0).sum()))
inner=np.zeros(plate.shape[:2],bool); inner[400:650,840:1070]=True; inner[402:648,842:1068]=False
print('webp boundary ring max diff vs plate:', int(np.abs(w-v10).sum(2)[inner].max()))
import glob
cur=sorted(glob.glob('current_time_*.png'))[-1]
print('current still', cur)
