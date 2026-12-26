
import numpy as np, cv2
ids=[0,40,80,120,140,180]
tops=[]; bots=[]
for i in ids:
    fr=cv2.imread(f'/workspace/manifest/v13/test/f{i:03d}.png')
    t=cv2.resize(fr[0:160,740:1180], None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST)
    b=cv2.resize(fr[905:1080,740:1180], None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST)
    cv2.putText(t,str(i),(8,28),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)
    tops.append(t); bots.append(b)
cv2.imwrite('/workspace/manifest/v13/test_extremes.png', np.vstack([np.hstack(tops), np.hstack(bots)]))
print('ok')
