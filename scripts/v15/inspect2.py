
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
g = np.load('/workspace/manifest/v12/glow_hp.npy')
st = p - g
def amp(a, k=4):
    return np.clip(a*k+128,0,255)
# highpass of static and glow
def hp(a): return a - cv2.GaussianBlur(a,(0,0),3)
top=(slice(0,175),slice(680,1240)); bot=(slice(890,1080),slice(680,1240))
for nm,reg in [('top',top),('bot',bot)]:
    cv2.imwrite(f'/workspace/manifest/v15/i_sthp_{nm}.png', cv2.resize(amp(hp(st[reg]),3).astype(np.uint8),None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(f'/workspace/manifest/v15/i_glowhp_{nm}.png', cv2.resize(amp(hp(g[reg]),4).astype(np.uint8),None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(f'/workspace/manifest/v15/i_stlow_{nm}.png', cv2.resize(np.clip(cv2.GaussianBlur(st[reg],(0,0),4)*1.6,0,255).astype(np.uint8),None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST))
# glow negative stats
print('glow min', g.min(), 'neg count', int((g<-1).sum()), 'neg < -5', int((g<-5).sum()))
gm = g.mean(2)
for nm,(y0,y1) in {'top':(0,150),'bot':(915,1080)}.items():
    sub = gm[y0:y1]
    print(nm, 'glow mean by x bands')
    print([round(float(sub[:,x:x+20].mean()),2) for x in range(680,1240,20)])
    print(' glow hp std by x bands', [round(float(hp(gm)[y0:y1,x:x+20].std()),2) for x in range(680,1240,20)])
# support of glow
nz = np.abs(g).max(2) > 0.5
for y in [0,50,100,140,147,150,915,930,1000,1070]:
    xs = np.where(nz[y])[0]
    print('row',y,'glow support', (xs.min(), xs.max()) if len(xs) else None, 'count', len(xs))
