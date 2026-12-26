
import numpy as np, cv2
OUT='/workspace/manifest/v13'
p=cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
glow=np.load('/workspace/manifest/v12/glow_hp.npy').astype(np.float32)
static=p-glow
H,W=p.shape[:2]
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
TOP_ATTACH=148.0; BOT_ATTACH=916.0
d_top=np.clip((TOP_ATTACH-ys)/TOP_ATTACH,0,1)
d_bot=np.clip((ys-BOT_ATTACH)/(H-1-BOT_ATTACH),0,1)
d=np.where(ys<540,d_top,d_bot).astype(np.float32)
env=d*d*(3-2*d)
col=np.clip((xs-700)/30,0,1)*np.clip((1220-xs)/30,0,1)
vert=((ys<TOP_ATTACH)|(ys>BOT_ATTACH)).astype(np.float32)
env=(env*col*vert).astype(np.float32)

def raw(phase, amp):
    top=(0.85*np.sin(2*np.pi*0.55*d - phase)+0.25*np.sin(phase + 0.4))
    bot=(0.85*np.sin(2*np.pi*0.55*d - phase + 1.7)+0.25*np.sin(phase + 1.9))
    return (env*np.where(ys<540,top,bot)*amp).astype(np.float32)

def render(dx):
    moved=cv2.remap(glow,(xs-dx).astype(np.float32),ys,interpolation=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return static+moved

for amp in [40, 48]:
    d0=raw(0, amp)
    tiles=[]
    mx=0
    for i in range(0,240,20):
        dx=raw(2*np.pi*i/240, amp)-d0
        mx=max(mx, float(np.abs(dx).max()))
        fr=np.clip(np.rint(render(dx)),0,255).astype(np.uint8)
        t=cv2.resize(fr[0:158,730:1190], None, fx=1.15, fy=1.15)
        b=cv2.resize(fr[905:1080,730:1190], None, fx=1.15, fy=1.15)
        cv2.putText(t, f'{amp}:{i}', (4,20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
        tiles.append(np.vstack([t,b]))
    # max over loop
    for i in range(240):
        dx=raw(2*np.pi*i/240, amp)-d0
        mx=max(mx, float(np.abs(dx).max()))
    print('amp', amp, 'max', round(mx,2))
    cv2.imwrite(f'{OUT}/low_{amp}.png', np.hstack(tiles))
    f0=render(raw(0,amp)-d0)
    print(' f0 max diff', float(np.abs(f0-p).max()))
