import cv2,numpy as np
bg=np.load('background_plate.npy').astype(np.float32)
al=np.load('flame_alpha.npy'); sup=np.load('sup_g.npy')
H,W=bg.shape[:2]
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
TOP_ATTACH=148.0; BOT_ATTACH=919.0
d_top=np.clip((TOP_ATTACH-ys)/TOP_ATTACH,0,1)
d_bot=np.clip((ys-BOT_ATTACH)/(H-1-BOT_ATTACH),0,1)
env=np.where(ys<540,d_top,d_bot).astype(np.float32)
env=env*env*(3-2*env)
col=np.clip((xs-700)/30,0,1)*np.clip((1220-xs)/30,0,1)
vert=((ys<=TOP_ATTACH)|(ys>=BOT_ATTACH)).astype(np.float32)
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
LEAD=0.030
def displacement(i):
    u=i/N
    top=curve(u-LEAD*d_top)
    bot=curve(u-LEAD*d_bot-0.025)
    sig=np.where(ys<540,top,bot)
    if i==0 or i==N-1: sig=np.zeros_like(sig)
    return (env*AMP*sig).astype(np.float32)
def warp(img, dx):
    return cv2.remap(img,(xs-dx).astype(np.float32),ys,interpolation=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
band=np.zeros((H,W),bool); band[:140]=True; band[930:]=True
frames={}; masks={}
for i in range(0,240,4):
    dx=displacement(i)
    masks[i]=warp(sup,dx)
    frames[i]=cv2.imread(f'seq/f{i:03d}.png').astype(np.float32)
for i in [36,80,124,156]:
    m=band & (masks[i]<0.02)
    dd=np.abs(frames[i]-bg).mean(2)
    print(i,'bg px',int(m.sum()),'mean vs plate',round(float(dd[m].mean()),3),'p99',round(float(np.percentile(dd[m],99)),2),'max',round(float(dd[m].max()),2))
worst=(0,0,0,0,0)
for i in frames:
  for j in frames:
    if j<=i: continue
    m=band & (masks[i]<0.02) & (masks[j]<0.02)
    if m.sum()<1000: continue
    d=np.abs(frames[i]-frames[j]).mean(2)
    md=float(d[m].mean())
    if md>worst[2]:
        worst=(i,j,md,int(m.sum()), float(d[m].max()))
print('worst pair', worst)
# outside flame bands, whole frame vs frame 0
f0=frames[0]
rest=np.zeros((H,W),bool); rest[160:910]=True
mx=0
for i in frames:
    mx=max(mx, float(np.abs(frames[i]-f0)[rest].max()))
print('outside bands max change vs f0', mx)
