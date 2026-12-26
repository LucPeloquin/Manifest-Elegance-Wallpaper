import numpy as np, cv2, os
OUT='/workspace/manifest/v15'
v=cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
bg=np.load(f'{OUT}/background_plate.npy').astype(np.float32)
filled=np.load(f'{OUT}/filled_mask.npy').copy(); filled[148:920]=False
H,W=v.shape[:2]

def lstd(im, s=3.5):
    g=im.mean(2)
    hp=g-cv2.GaussianBlur(g,(0,0),1.2)
    m=cv2.GaussianBlur(hp,(0,0),s)
    m2=cv2.GaussianBlur(hp*hp,(0,0),s)
    return np.sqrt(np.maximum(m2-m*m,0))
sb=lstd(bg); sv=lstd(v)
a=np.clip(1-sv/np.maximum(sb,1e-3),0,1)
a=cv2.GaussianBlur(a,(0,0),1.2)
a=a*filled
a=np.where(a<0.08,0,a).astype(np.float32)
res=(v-bg).mean(2)
res_s=cv2.GaussianBlur(res,(0,0),sigmaX=3,sigmaY=6)
pres=np.clip((res_s-4)/10,0,1)
sup=np.clip(np.maximum(a,pres),0,1)
sup=cv2.GaussianBlur(sup,(0,0),1.0)
sup=np.where(filled,sup,0).astype(np.float32)
P=((v-bg*(1-a[...,None]))*sup[...,None]).astype(np.float32)

ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
TOP_ATTACH=148.0; BOT_ATTACH=919.0
d_top=np.clip((TOP_ATTACH-ys)/TOP_ATTACH,0,1)
d_bot=np.clip((ys-BOT_ATTACH)/(H-1-BOT_ATTACH),0,1)
d=np.where(ys<540,d_top,d_bot).astype(np.float32)
env=d*d*(3-2*d)
col=np.clip((xs-700)/30,0,1)*np.clip((1220-xs)/30,0,1)
vert=((ys<=TOP_ATTACH)|(ys>=BOT_ATTACH)).astype(np.float32)
env=(env*col*vert).astype(np.float32)
N=240; AMP=58.0
KT=[0.0,0.14,0.30,0.46,0.62,0.78,0.90,1.0]
KV=[0.0,1.0,-1.0,0.90,-0.85,0.0,0.0,0.0]
def curve(u):
    u=np.asarray(u,dtype=np.float64)
    out=np.zeros_like(u)
    for k in range(len(KT)-1):
        t0,t1=KT[k],KT[k+1]
        m=(u>=t0)&((u<=t1) if k==len(KT)-2 else (u<t1))
        aa=(u[m]-t0)/(t1-t0)
        s=0.5-0.5*np.cos(np.pi*aa)
        out[m]=KV[k]*(1-s)+KV[k+1]*s
    return out
LEAD=0.030
def displacement(i):
    u=i/N
    top=curve(u-LEAD*d_top)
    bot=curve(u-LEAD*d_bot-0.025)
    sig=np.where(ys<540,top,bot)
    if i==0 or i==N-1:
        sig=np.zeros_like(sig)
    return (env*AMP*sig).astype(np.float32)

def warp(img, dx):
    return cv2.remap(img,(xs-dx).astype(np.float32),ys,interpolation=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)

os.makedirs('seq_alpha',exist_ok=True)
for i in [0,36,80,124,156,200,239]:
    dx=displacement(i)
    aw=np.clip(warp(a,dx),0,1)
    Pw=warp(P,dx)
    out=bg*(1-aw[...,None])+Pw
    cv2.imwrite(f'seq_alpha/f{i:03d}.png', np.clip(np.rint(out),0,255).astype(np.uint8))
    print(i,'dx',round(float(np.abs(dx).max()),2),'lo',int((out<-0.5).sum()),'hi',int((out>255.5).sum()))
f0=cv2.imread('seq_alpha/f000.png').astype(np.int16)
v8=v.astype(np.uint8).astype(np.int16)
d=np.abs(f0-v8)
print('f0 vs v10 max',int(d.max()),'mean',float(d.mean()),'p99',float(np.percentile(d,99)))
