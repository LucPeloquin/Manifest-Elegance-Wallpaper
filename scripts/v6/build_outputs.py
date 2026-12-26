import numpy as np, cv2, os
import render_v6_final as F
import render_v4b as R

os.makedirs('preview_frames', exist_ok=True)
os.makedirs('demo_frames', exist_ok=True)

# clock frames: dial crop x 840..1070, y 400..650 (230x250), one per minute of 12h
for m in range(720):
    h=m//60; mi=m%60
    p=F.render(*F.angles(h,mi))
    crop=p[400:650,840:1070]
    cv2.imwrite(f'preview_frames/m_{m:03d}.webp', crop, [cv2.IMWRITE_WEBP_QUALITY, 95])

# demo: 36 steps, 20 minutes apart, labelled loop
for i in range(36):
    m=i*20
    h=m//60; mi=m%60
    p=F.render(*F.angles(h,mi)).copy()
    cv2.rectangle(p,(0,0),(760,70),(0,0,0),-1)
    cv2.putText(p,'DEMO LOOP - not a live clock',(24,46),cv2.FONT_HERSHEY_SIMPLEX,1.1,(235,235,235),2,cv2.LINE_AA)
    cv2.putText(p,f'step {h:02d}:{mi:02d}',(24,1050),cv2.FONT_HERSHEY_SIMPLEX,0.9,(220,220,220),2,cv2.LINE_AA)
    cv2.imwrite(f'demo_frames/f_{i:03d}.png',p)
print('frames done')

# side-by-side sprites, straightened, on neutral grey
bg=np.full_like(R.M,70)
def comp(c,a): return c*a[:,:,None]+bg*(1-a[:,:,None])
def straight(img,deg):
    Rm=cv2.getRotationMatrix2D(tuple(R.PIV),deg,1.0)
    return cv2.warpAffine(img,Rm,(img.shape[1],img.shape[0]),flags=cv2.INTER_CUBIC)
hour_src=comp(R.M,R.ha)
hour_geo=comp(R.col,R.a_geo)
min_old=straight(comp(R.M,R.ma),61.5)
min_new=comp(F.MCOL,F.MA)
def zz(x): return cv2.resize(np.clip(x[425:545,920:990],0,255).astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
tiles=[zz(hour_src),zz(hour_geo),zz(min_new),zz(min_old)]
labels=['hour hand (original art)','hour hand (as drawn when moved)','minute hand (restyled)','minute hand (original art)']
out=[]
for t,l in zip(tiles,labels):
    t=cv2.copyMakeBorder(t,50,0,0,0,cv2.BORDER_CONSTANT,value=(30,30,30))
    cv2.putText(t,l,(8,34),cv2.FONT_HERSHEY_SIMPLEX,0.7,(240,240,240),2,cv2.LINE_AA)
    out.append(t); out.append(np.full((t.shape[0],8,3),30,np.uint8))
cv2.imwrite('side_by_side_minute_vs_hour.png',np.hstack(out))
print('side by side done')
