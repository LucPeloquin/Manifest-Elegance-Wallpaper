import numpy as np,cv2,os
src=open('render_v4b.py').read().split('out=os.environ')[0]
exec(src)
poly=np.load('glass_cand.npy').astype(np.int32)
glass=np.zeros((H,W),np.uint8); cv2.fillPoly(glass,[poly],1)
glass_a=cv2.GaussianBlur(glass.astype(np.float32),(0,0),0.7)
tiles=[]
for h in range(0,360,30):
    m=(h*12)%360
    p=render(h,m)
    cv2.polylines(p,[poly],True,(0,0,255),1)
    t=cv2.resize(p[405:630,855:1055],None,fx=1.6,fy=1.6)
    cv2.putText(t,str(h),(5,20),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)
    tiles.append(t)
rows=[np.hstack(tiles[i:i+4]) for i in range(0,12,4)]
cv2.imwrite('sweep.png',np.vstack(rows))
# wide zooms
os.makedirs('b',exist_ok=True)
for n in ['recomposite_original','preview_0900','preview_1010','preview_0440','preview_0735']:
    p=cv2.imread('b/'+n+'.png')
    cv2.imwrite('b/wide_'+n+'.png',cv2.resize(p[400:640,850:1060],None,fx=2.5,fy=2.5,interpolation=cv2.INTER_CUBIC))
