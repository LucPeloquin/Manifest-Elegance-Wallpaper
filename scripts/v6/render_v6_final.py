import numpy as np, cv2, os
import render_v4b as R

# Minute hand restyled to the hour hand's synthetic style (same stroke width,
# same colour profile, same rounded ends), keeping the minute hand's own length.
# Measured along each hand's axis from the pivot (v):
#   hour   outer v 17.0 .. 99.3
#   minute outer v 16.8 .. 72.8
MIN_V1 = 72.8
MIN_V0 = 17.0

def sd_minute():
    u,v = R.local(0.0)
    sd_o = R.sd_rr(u,v,-0.9,17.3,MIN_V0,MIN_V1,8.0)
    sd_i = R.sd_rr(u,v,-0.6,9.0,MIN_V0+8.5,MIN_V1-8.3,5.0)
    a = (np.clip(0.5-sd_o/1.3,0,1)*np.clip(0.5+sd_i/1.3,0,1)).astype(np.float32)
    t = -sd_o
    col = np.zeros_like(R.M)
    for c in range(3):
        col[:,:,c] = np.interp(np.clip(t,-0.6,8.5), R.prof_d, R.prof_c[:,c])
    return col, a

MCOL, MA = sd_minute()

def render(h_ang, m_ang):
    out = R.B.copy()
    tt = np.clip(R.angdiff(h_ang,0)/6.0,0,1)
    o1 = R.ov(out, R.rotate(R.M,h_ang), R.rotate(R.ha,h_ang))
    o2 = R.ov(out, R.rotate(R.col,h_ang), R.rotate(R.a_geo,h_ang))
    out = o1*(1-tt)+o2*tt
    # minute hand: restyled sprite, drawn pointing up at angle 0, rotated to m_ang
    out = R.ov(out, R.rotate(MCOL,m_ang), R.rotate(MA,m_ang))
    out = R.ov(out, R.M, R.hub_a)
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
    print('done')
