
import numpy as np, cv2, os
OUT='/workspace/manifest/v13'
p=cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
glow=np.load('/workspace/manifest/v12/glow_hp.npy').astype(np.float32)
static=p-glow
H,W=p.shape[:2]
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
TOP_ATTACH=148.0; BOT_ATTACH=916.0
d_top=np.clip((TOP_ATTACH-ys)/TOP_ATTACH,0,1)
d_bot=np.clip((ys-BOT_ATTACH)/(H-1-BOT_ATTACH),0,1)
d=np.where(ys<540,d_top,d_bot)
env=d*d*(3-2*d)
col=np.clip((xs-700)/30,0,1)*np.clip((1220-xs)/30,0,1)
vert=((ys<TOP_ATTACH)|(ys>BOT_ATTACH)).astype(np.float32)
env=(env*col*vert).astype(np.float32)
AMP=42.0
N=240

def wave(phase, extra):
    return (0.62*np.sin(2*np.pi*1.05*d - phase + extra[0])+0.30*np.sin(2*np.pi*1.85*d + phase + extra[1])+0.28*np.sin(phase + extra[2]))

def raw(phase):
    top=wave(phase,(0.0,1.15,0.35))
    bot=wave(phase,(2.05,0.25,1.85))
    return (env*np.where(ys<540,top,bot)*AMP).astype(np.float32)

d0=raw(0.0)

def displacement(phase):
    return raw(phase)-d0

def render(phase, layer=glow):
    dx=displacement(phase)
    moved=cv2.remap(layer,(xs-dx).astype(np.float32),ys,interpolation=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return static+moved, dx

os.makedirs(f'{OUT}/test', exist_ok=True)
f0,dx0=render(0)
print('frame0 dx max', float(np.abs(dx0).max()))
print('frame0 vs v10 max', float(np.abs(f0-p).max()), 'mean', float(np.abs(f0-p).mean()))
print('frame0 beam max', float(np.abs(f0-p)[0:152,750:1140].max()), float(np.abs(f0-p)[910:,750:1140].max()))

idxs=[0,20,40,60,80,100,120,140,160,180,200,220]
crops_t=[]; crops_b=[]
for i in idxs:
    out,dx=render(2*np.pi*i/N)
    fr=np.clip(np.rint(out),0,255).astype(np.uint8)
    cv2.imwrite(f'{OUT}/test/f{i:03d}.png', fr)
    t=cv2.resize(fr[0:155,740:1180], None, fx=1.2, fy=1.2)
    b=cv2.resize(fr[910:1080,740:1180], None, fx=1.2, fy=1.2)
    cv2.putText(t,str(i),(6,20),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1)
    crops_t.append(t); crops_b.append(b)
    print(i,'max dx', round(float(np.abs(dx).max()),2), 'beam mean diff', round(float(np.abs(out-p)[0:150,760:1135].mean()),2))
cv2.imwrite(f'{OUT}/test_sheet.png', np.vstack([np.hstack(crops_t), np.hstack(crops_b)]))
# frame0 comparison
v10=np.clip(np.rint(p),0,255).astype(np.uint8)
f0u=np.clip(np.rint(f0),0,255).astype(np.uint8)
top=np.hstack([cv2.resize(v10[0:155,720:1180],None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST), cv2.resize(f0u[0:155,720:1180],None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)])
bot=np.hstack([cv2.resize(v10[910:1080,720:1180],None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST), cv2.resize(f0u[910:1080,720:1180],None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)])
cv2.imwrite(f'{OUT}/test_f0_vs_v10.png', np.vstack([top,bot]))
