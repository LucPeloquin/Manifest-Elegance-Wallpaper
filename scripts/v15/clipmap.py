import numpy as np, cv2
bg=np.load('background_plate.npy').astype(np.float32)
a=np.load('flame_alpha.npy'); P=np.load('flame_premult.npy')
H,W=bg.shape[:2]
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
d_top=np.clip((148.0-ys)/148.0,0,1)
d_bot=np.clip((ys-919.0)/(H-1-919.0),0,1)
env=np.where(ys<540,d_top,d_bot).astype(np.float32)
env=env*env*(3-2*env)
col=np.clip((xs-700)/30,0,1)*np.clip((1220-xs)/30,0,1)
vert=((ys<=148.0)|(ys>=919.0)).astype(np.float32)
env=(env*col*vert).astype(np.float32)
N=240; AMP=58.0
KT=[0.0,0.14,0.30,0.46,0.62,0.78,0.90,1.0]
KV=[0.0,1.0,-1.0,0.90,-0.85,0.0,0.0,0.0]
def curve(u):
    u=np.asarray(u,dtype=np.float64); out=np.zeros_like(u)
    for k in range(len(KT)-1):
        t0,t1=KT[k],KT[k+1]
        m=(u>=t0)&((u<=t1) if k==len(KT)-2 else (u<t1))
        aa=(u[m]-t0)/(t1-t0); s=0.5-0.5*np.cos(np.pi*aa)
        out[m]=KV[k]*(1-s)+KV[k+1]*s
    return out
def displacement(i):
    u=i/N
    top=curve(u-0.030*d_top)
    bot=curve(u-0.030*d_bot-0.025)
    sig=np.where(ys<540,top,bot)
    if i==0 or i==N-1: sig=np.zeros_like(sig)
    return (env*AMP*sig).astype(np.float32)
def warp(img, dx):
    return cv2.remap(img,(xs-dx).astype(np.float32),ys,interpolation=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
acc=np.zeros((H,W),np.int32)
for i in range(N):
    dx=displacement(i)
    out=bg*(1-np.clip(warp(a,dx),0,1)[...,None])+warp(P,dx)
    acc += (out < -0.5).any(2)
print('pixels clipped low in any frame', int((acc>0).sum()), 'max frames', int(acc.max()))
vis=np.clip(acc*8,0,255).astype(np.uint8)
cv2.imwrite('clip_lo_map.png', np.vstack([vis[0:148,740:1160], vis[920:1080,740:1160]]))
