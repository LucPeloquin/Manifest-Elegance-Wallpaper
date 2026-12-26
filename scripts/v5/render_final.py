import numpy as np, cv2, os
import render_v5b as R
from render_v5 import glass, glass_a, B, M, hub_a, ov, PIV, POSES
from caps import filled_outer

CAP_DIST = 14.0
CAP_RADIUS = 14.0
dist_out = cv2.distanceTransform((glass==0).astype(np.uint8), cv2.DIST_L2, 5)

def exit_point(theta):
    th=np.deg2rad(theta); d=np.array([np.sin(th),-np.cos(th)])
    t=0.0; last=PIV.copy()
    while t<220:
        p=PIV+d*t
        x,y=int(round(p[0])),int(round(p[1]))
        if x<0 or y<0 or x>=glass.shape[1] or y>=glass.shape[0] or glass[y,x]==0:
            return last
        last=p; t+=0.25
    return last

def cap_stroke(a, theta):
    outpx=(a>0.3)&(glass==0)
    if outpx.sum()<8:
        return np.zeros_like(a)
    if float(dist_out[outpx].max()) <= CAP_DIST:
        return np.zeros_like(a)
    outer=filled_outer(a)
    outside_outer=((outer>0)&(glass==0)).astype(np.uint8)
    adj=cv2.dilate(outside_outer, np.ones((3,3),np.uint8))
    cut=((adj>0)&(outer>0)&(glass>0)).astype(np.uint8)
    stroke=cv2.dilate(cut, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    stroke=((stroke>0)&(outer>0)&(glass>0)).astype(np.float32)
    ep=exit_point(theta)
    yy,xx=np.mgrid[0:a.shape[0],0:a.shape[1]]
    rad=np.sqrt((xx-ep[0])**2+(yy-ep[1])**2)
    stroke*=np.clip((CAP_RADIUS-rad)/2.0+0.5,0,1)
    return cv2.GaussianBlur(stroke,(0,0),0.6)

def render(h_ang, m_ang):
    out=B.copy()
    h_col,h_a,m_col,m_a=R.hand_layers(h_ang,m_ang)
    out=ov(out,h_col,h_a)
    out=ov(out,m_col,m_a)
    out=ov(out,M,hub_a)
    for a,c,th in [(h_a,h_col,h_ang),(m_a,m_col,m_ang)]:
        cap=cap_stroke(a, th)
        if cap.max()>0:
            w=a>0.7
            col=np.percentile(c[w], 92, axis=0)
            cc=np.zeros_like(c); cc[:]=col
            out=ov(out,cc,np.clip(cap,0,1))
    out=out*glass_a[:,:,None]+B*(1-glass_a[:,:,None])
    return np.clip(out,0,255).astype(np.uint8)

def angles(hour, minute):
    return (hour%12)*30 + minute*0.5, minute*6

if __name__=='__main__':
    rec=render(0,61.5)
    cv2.imwrite('recomposite_original.png',rec)
    cv2.imwrite('wide_recomposite_original.png', cv2.resize(rec[400:650,840:1070],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
    cv2.imwrite('zoom_recomposite_original.png', cv2.resize(rec[420:630,890:1050],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
    for name,hh,mmn in POSES:
        p=render(hh,mmn)
        cv2.imwrite(f'preview_{name}.png',p)
        cv2.imwrite(f'wide_preview_{name}.png', cv2.resize(p[400:650,840:1070],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
        cv2.imwrite(f'zoom_{name}.png', cv2.resize(p[420:630,890:1050],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
    cv2.imwrite('background_plate.png', np.clip(B,0,255).astype(np.uint8))
    cv2.imwrite('zoom_background_plate.png', cv2.resize(np.clip(B[420:630,890:1050],0,255).astype(np.uint8),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
    np.save('glass_poly_v5.npy', __import__('glass_mask').POLY)
    print('done')
