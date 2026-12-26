import numpy as np, cv2, os
import render_v4b as R

def render(h_ang, m_ang):
    out=R.B.copy()
    tt=np.clip(R.angdiff(h_ang,0)/6.0,0,1)
    o1=R.ov(out, R.rotate(R.M,h_ang), R.rotate(R.ha,h_ang))
    o2=R.ov(out, R.rotate(R.col,h_ang), R.rotate(R.a_geo,h_ang))
    out=o1*(1-tt)+o2*tt
    out=R.ov(out, R.rotate(R.M,m_ang-61.5), R.rotate(R.ma,m_ang-61.5))
    out=R.ov(out,R.M,R.hub_a)
    return np.clip(out,0,255).astype(np.uint8)

def angles(hour, minute):
    return (hour%12)*30 + minute*0.5, minute*6.0

def wide(img):
    return cv2.resize(img[400:660,820:1090],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)

POSES=[('recomposite_original',0,61.5),('0900',270,0),('1010',30*10+0.5*10,60),('0440',30*4+0.5*40,6*40),('0735',30*7+0.5*35,6*35)]

if __name__=='__main__':
    for name,hh,mmn in POSES:
        p=render(hh,mmn)
        fn = name if name=='recomposite_original' else 'preview_'+name
        cv2.imwrite(fn+'.png',p)
        cv2.imwrite('wide_'+fn+'.png',wide(p))
        cv2.imwrite('zoom_'+fn+'.png', cv2.resize(p[420:630,890:1050],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
    cv2.imwrite('background_plate.png',np.clip(R.B,0,255).astype(np.uint8))
    cv2.imwrite('zoom_background_plate.png', cv2.resize(np.clip(R.B[420:630,890:1050],0,255).astype(np.uint8),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
    # sweep every 20 minutes
    tiles=[]
    for m in range(0,720,20):
        h=m//60; mi=m%60
        p=render(*angles(h,mi))
        t=wide(p)
        t=cv2.resize(t,None,fx=0.5,fy=0.5)
        cv2.putText(t,f'{h}:{mi:02d}',(6,22),0,0.7,(0,255,255),2)
        tiles.append(t)
    rows=[np.hstack(tiles[i:i+6]) for i in range(0,len(tiles),6)]
    cv2.imwrite('sweep.png',np.vstack(rows))
    print('done')
