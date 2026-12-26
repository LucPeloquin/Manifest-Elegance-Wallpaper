import numpy as np,cv2,os
from render_v5 import *
from caps import cap_alpha, filled_outer

def hand_layers(h_ang,m_ang):
    tt=np.clip(angdiff(h_ang,0)/6.0,0,1)
    h_col = rotate(M,h_ang)*(1-tt)+rotate(col,h_ang)*tt
    h_a = rotate(ha,h_ang)*(1-tt)+rotate(a_geo,h_ang)*tt
    m_col = rotate(M,m_ang-61.5)
    m_a = rotate(ma,m_ang-61.5)
    return h_col,h_a,m_col,m_a

CAP_W=float(os.environ.get('CAP_W','3.2'))
CAP_ON=os.environ.get('CAP_ON','1')=='1'

def render_caps(h_ang,m_ang, return_caps=False):
    out=B.copy()
    h_col,h_a,m_col,m_a=hand_layers(h_ang,m_ang)
    out=ov(out,h_col,h_a)
    out=ov(out,m_col,m_a)
    out=ov(out,M,hub_a)
    caps=[]
    if CAP_ON:
        for a,c in [(h_a,h_col),(m_a,m_col)]:
            cap,outside=cap_alpha(a,glass,CAP_W)
            caps.append((cap,outside))
            if cap.max()>0:
                # color: local hand color, blurred so the cap reads as the outline tone
                cc=cv2.GaussianBlur(c,(0,0),1.0)
                out=ov(out,cc,cap*0.95)
    out=out*glass_a[:,:,None]+B*(1-glass_a[:,:,None])
    img=np.clip(out,0,255).astype(np.uint8)
    return (img,caps) if return_caps else img

if __name__=='__main__':
    outdir=os.environ.get('OUT','b')
    os.makedirs(outdir,exist_ok=True)
    rec=render_caps(0,61.5)
    cv2.imwrite(f'{outdir}/recomposite_original.png',rec)
    for name,hh,mmn in POSES:
        p,caps=render_caps(hh,mmn,True)
        cv2.imwrite(f'{outdir}/preview_{name}.png',p)
        cv2.imwrite(f'{outdir}/wide_preview_{name}.png', cv2.resize(p[400:650,840:1070],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
        print(name,[(round(float(c.max()),2),int(o)) for c,o in caps])
    cv2.imwrite(f'{outdir}/wide_recomposite_original.png', cv2.resize(rec[400:650,840:1070],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
