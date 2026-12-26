import numpy as np,cv2,os
from common import *
from glass_mask import POLY, glass_alpha
M,B0=load()
B=cv2.imread('../v3/background_plate.png').astype(np.float32)
H,W=M.shape[:2]
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
rad=np.sqrt((xs-PIV[0])**2+(ys-PIV[1])**2)
ha=np.load('../v3/ha_t.npy').astype(np.float32); ma=np.load('../v3/ma_t.npy').astype(np.float32)

def local(theta):
    th=np.deg2rad(theta)
    d=np.array([np.sin(th),-np.cos(th)])
    n=np.array([np.cos(th),np.sin(th)])
    relx=xs-PIV[0]; rely=ys-PIV[1]
    u=relx*n[0]+rely*n[1]
    v=relx*d[0]+rely*d[1]
    return u,v
def sd_rr(u,v,uc,half_w,v0,v1,r):
    cy=(v0+v1)/2; hy=(v1-v0)/2
    qx=np.abs(u-uc)-(half_w-r)
    qy=np.abs(v-cy)-(hy-r)
    outside=np.sqrt(np.maximum(qx,0)**2+np.maximum(qy,0)**2)
    inside=np.minimum(np.maximum(qx,qy),0)
    return outside+inside-r
uh,vh=local(0.0)
sd_o=sd_rr(uh,vh,-0.9,17.3,17.0,99.3,8.0)
sd_i=sd_rr(uh,vh,-0.6,9.0,25.5,91.0,5.0)
a_geo=(np.clip(0.5-sd_o/1.3,0,1)*np.clip(0.5+sd_i/1.3,0,1)).astype(np.float32)
t=-sd_o
prof_d=np.array([-0.6,0,1,2,3,4,5,6,7,8.5],np.float32)
prof_c=np.array([[150,95,115],[185,115,140],[215,160,185],[245,210,232],[255,232,252],[252,226,246],[236,200,224],[211,167,190],[190,135,160],[175,115,140]],np.float32)
col=np.zeros_like(M)
for c in range(3):
    col[:,:,c]=np.interp(np.clip(t,-0.6,8.5),prof_d,prof_c[:,c])

glass_a, glass = glass_alpha(H,W)
hub_a=np.clip((19.6-rad)/1.4,0,1).astype(np.float32)

def rotate(img, deg_cw):
    R=cv2.getRotationMatrix2D(tuple(PIV), -deg_cw, 1.0)
    return cv2.warpAffine(img, R, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
def ov(dst,color,a): return color*a[:,:,None]+dst*(1-a[:,:,None])
def angdiff(a,b):
    d=(a-b+180)%360-180
    return abs(d)
def render(h_ang,m_ang):
    out=B.copy()
    tt=np.clip(angdiff(h_ang,0)/6.0,0,1)
    o1=ov(out, rotate(M,h_ang), rotate(ha,h_ang))
    o2=ov(out, rotate(col,h_ang), rotate(a_geo,h_ang))
    out=o1*(1-tt)+o2*tt
    out=ov(out, rotate(M,m_ang-61.5), rotate(ma,m_ang-61.5))
    out=ov(out,M,hub_a)
    # bezel sits above the hands: restore the plate outside the glass
    out=out*glass_a[:,:,None]+B*(1-glass_a[:,:,None])
    return np.clip(out,0,255).astype(np.uint8)

def zoom(img,name):
    cv2.imwrite(name, cv2.resize(img[420:630,890:1050],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
def wide(img,name):
    cv2.imwrite(name, cv2.resize(img[400:650,840:1070],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
POSES=[('0900',270,0),('1010',30*10+0.5*10,60),('0440',30*4+0.5*40,6*40),('0735',30*7+0.5*35,6*35)]
if __name__=='__main__':
    rec=render(0,61.5)
    cv2.imwrite('recomposite_original.png',rec); zoom(rec,'zoom_recomposite_original.png'); wide(rec,'wide_recomposite_original.png')
    for name,hh,mmn in POSES:
        p=render(hh,mmn)
        cv2.imwrite(f'preview_{name}.png',p); zoom(p,f'zoom_{name}.png'); wide(p,f'wide_preview_{name}.png')
    cv2.imwrite('background_plate.png',np.clip(B,0,255).astype(np.uint8))
    cv2.imwrite('zoom_background_plate.png', cv2.resize(np.clip(B[420:630,890:1050],0,255).astype(np.uint8),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
    np.save('glass_poly_v5.npy',POLY)
    print('done')
