import numpy as np, cv2, os, sys
sys.path.insert(0,'.')
import render_v4b as R

poly=np.load('glass_clip.npy').astype(np.int32)
H,W=R.M.shape[:2]
glass=np.zeros((H,W),np.uint8); cv2.fillPoly(glass,[poly],1)
din=cv2.distanceTransform(glass, cv2.DIST_L2, 5)

def filled_outer(a, thr=0.3):
    m=(a>thr).astype(np.uint8)
    m=cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    cnts,_=cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    f=np.zeros_like(m)
    if cnts:
        c=max(cnts,key=cv2.contourArea)
        cv2.drawContours(f,[c],-1,1,cv2.FILLED)
    return f

def layers(h_ang,m_ang):
    tt=np.clip(R.angdiff(h_ang,0)/6.0,0,1)
    h_col=R.rotate(R.M,h_ang)*(1-tt)+R.rotate(R.col,h_ang)*tt
    h_a=R.rotate(R.ha,h_ang)*(1-tt)+R.rotate(R.a_geo,h_ang)*tt
    m_col=R.rotate(R.M,m_ang-61.5)
    m_a=R.rotate(R.ma,m_ang-61.5)
    return [(h_col,h_a),(m_col,m_a)]

CAP_W=float(os.environ.get('CAP_W','3.0'))

def cap_for(a):
    outside=((a>0.3)&(glass==0)&(R.rad>24))
    if outside.sum()<12:
        return np.zeros_like(a), None
    outer=filled_outer(a)
    # boundary pixels of glass that lie within the hand's outer silhouette and touch outside hand pixels
    out_outer=((outer>0)&(glass==0)).astype(np.uint8)
    near_out=cv2.dilate(out_outer,np.ones((3,3),np.uint8))>0
    band=(glass>0)&(din<=CAP_W)&(outer>0)
    # restrict to boundary segments adjacent to the exiting part
    seed=(band&near_out).astype(np.uint8)
    if seed.sum()==0:
        return np.zeros_like(a), None
    # grow seed along the band within the silhouette so the cap spans the whole cut
    bandu=band.astype(np.uint8)
    grown=seed.copy()
    for _ in range(60):
        nxt=cv2.dilate(grown,np.ones((3,3),np.uint8))&bandu
        if (nxt==grown).all(): break
        grown=nxt
    cap=cv2.GaussianBlur(grown.astype(np.float32),(0,0),0.6)
    return cap, grown

def render(h_ang,m_ang, caps_on=True, debug=False):
    out=R.B.copy()
    L=layers(h_ang,m_ang)
    for col,a in L:
        out=R.ov(out,col,a*R.glass_a)
    out=R.ov(out,R.M,R.hub_a)
    caps=[]
    if caps_on:
        for col,a in L:
            cap,g=cap_for(a)
            caps.append(cap)
            if cap.max()>0:
                # outline colour: bright pixels of this hand inside glass
                w=(a>0.6)&(glass>0)&(din>CAP_W+1)
                if w.sum()<5: w=(a>0.4)
                lum=col.mean(axis=2)
                sel=w&(lum>=np.percentile(lum[w],70))
                c=np.median(col[sel],axis=0)
                cc=np.zeros_like(col); cc[:]=c
                out=R.ov(out,cc,np.clip(cap,0,1)*0.95)
    img=np.clip(out,0,255).astype(np.uint8)
    return (img,caps) if debug else img

def wide(img):
    return cv2.resize(img[400:650,840:1070],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)

if __name__=='__main__':
    out=os.environ.get('OUT','t1'); os.makedirs(out,exist_ok=True)
    rec=render(0,61.5)
    cv2.imwrite(f'{out}/recomposite_original.png',rec); cv2.imwrite(f'{out}/wide_recomposite_original.png',wide(rec))
    for name,hh,mmn in [('0900',270,0),('1010',30*10+0.5*10,60),('0440',30*4+0.5*40,6*40),('0735',30*7+0.5*35,6*35)]:
        p,caps=render(hh,mmn,debug=True)
        cv2.imwrite(f'{out}/preview_{name}.png',p); cv2.imwrite(f'{out}/wide_preview_{name}.png',wide(p))
        print(name,[int((c>0.3).sum()) for c in caps])
    cv2.imwrite(f'{out}/background_plate.png',np.clip(R.B,0,255).astype(np.uint8))
