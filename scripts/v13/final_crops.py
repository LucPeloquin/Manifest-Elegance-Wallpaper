
import numpy as np, cv2
v10=cv2.imread('/workspace/manifest/v10/preview_0440.png')
f0=cv2.imread('/workspace/manifest/v13/seq/f000.png')
# frame 0 next to v10
def up(img,y0,y1,x0,x1,sc=2):
    return cv2.resize(img[y0:y1,x0:x1], None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
top=np.hstack([up(v10,0,160,720,1200), up(f0,0,160,720,1200)])
bot=np.hstack([up(v10,900,1080,720,1200), up(f0,900,1080,720,1200)])
cv2.putText(top,'v10',(12,32),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
cv2.putText(top,'v13 frame 0',(920,32),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
cv2.putText(bot,'v10',(12,32),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
cv2.putText(bot,'v13 frame 0',(920,32),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
cv2.imwrite('/workspace/manifest/v13/frame0_vs_v10_top.png', top)
cv2.imwrite('/workspace/manifest/v13/frame0_vs_v10_bottom.png', bot)
cv2.imwrite('/workspace/manifest/v13/frame0_vs_v10.png', np.vstack([top,bot]))

ids=list(range(0,240,20))
tops=[]; bots=[]
for i in ids:
    fr=cv2.imread(f'/workspace/manifest/v13/seq/f{i:03d}.png')
    t=cv2.resize(fr[0:160,720:1200], None, fx=0.7, fy=0.7)
    b=cv2.resize(fr[900:1080,720:1200], None, fx=0.7, fy=0.7)
    cv2.putText(t,str(i),(6,20),cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1)
    tops.append(t); bots.append(b)
cv2.imwrite('/workspace/manifest/v13/contact_beams.png', np.vstack([np.hstack(tops), np.hstack(bots)]))

# larger extremes
tops=[]; bots=[]
for i in [0,40,80,120,160,200]:
    fr=cv2.imread(f'/workspace/manifest/v13/seq/f{i:03d}.png')
    t=fr[0:165,700:1220].copy(); b=fr[895:1080,700:1220].copy()
    cv2.putText(t,str(i),(8,24),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    tops.append(t); bots.append(b)
cv2.imwrite('/workspace/manifest/v13/extremes.png', np.vstack([np.hstack(tops), np.hstack(bots)]))
print('ok')
