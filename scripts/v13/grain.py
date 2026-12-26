
import numpy as np, cv2
p=cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
g=np.load('/workspace/manifest/v12/glow_hp.npy')
s=np.load('/workspace/manifest/v12/static.npy')
gm=g.mean(2)
sm=s.mean(2)
pm=p.mean(2)
print('glow abs mean by x bands, top y 0:140')
for x0 in range(740,1140,20):
    sl=(slice(0,140), slice(x0,x0+20))
    print(x0, 'glow mean', round(float(gm[sl].mean()),2), 'glow std', round(float(gm[sl].std()),2),
          'static std', round(float(sm[sl].std()),2), 'p mean', round(float(pm[sl].mean()),1))
print('bottom y 940:1080')
for x0 in range(740,1140,20):
    sl=(slice(940,1080), slice(x0,x0+20))
    print(x0, 'glow mean', round(float(gm[sl].mean()),2), 'glow std', round(float(gm[sl].std()),2),
          'static std', round(float(sm[sl].std()),2), 'p mean', round(float(pm[sl].mean()),1))

# high frequency of glow
hp = gm - cv2.GaussianBlur(gm,(0,0),1.5)
print('hp glow std top sides', float(hp[0:140,770:860].std()), float(hp[0:140,1060:1130].std()))
print('hp static std top sides', float((sm-cv2.GaussianBlur(sm,(0,0),1.5))[0:140,770:860].std()))
print('hp p std far bg', float((pm-cv2.GaussianBlur(pm,(0,0),1.5))[0:140,400:600].std()))
