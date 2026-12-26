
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

def wave(phase, extra):
    return (0.62*np.sin(2*np.pi*1.05*d - phase + extra[0])+0.30*np.sin(2*np.pi*1.85*d + phase + extra[1])+0.28*np.sin(phase + extra[2]))

def raw(phase, amp):
    top=wave(phase,(0.0,1.15,0.35))
    bot=wave(phase,(2.05,0.25,1.85))
    return (env*np.where(ys<540,top,bot)*amp).astype(np.float32)

def render(phase, amp, d0):
    dx=raw(phase, amp)-d0
    moved=cv2.remap(glow,(xs-dx).astype(np.float32),ys,interpolation=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return np.clip(np.rint(static+moved),0,255).astype(np.uint8), dx

rows=[]
for amp in [24, 28, 32, 36]:
    d0=raw(0, amp)
    mx=0; ms=0
    tiles_t=[]; tiles_b=[]
    for i in [0,60,90,120,150]:
        fr,dx=render(2*np.pi*i/240, amp, d0)
        mx=max(mx, float(np.abs(dx).max()))
        t=cv2.resize(fr[0:155,760:1160], None, fx=0.9, fy=0.9)
        b=cv2.resize(fr[910:1080,760:1160], None, fx=0.9, fy=0.9)
        cv2.putText(t, f'a{amp} {i}', (4,18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        tiles_t.append(t); tiles_b.append(b)
    # full loop max
    for i in range(240):
        dx=raw(2*np.pi*i/240, amp)-d0
        mx=max(mx, float(np.abs(dx).max()))
        ms=max(ms, float(np.abs(np.diff(dx[916:1080,960])).max()), float(np.abs(np.diff(dx[0:148,960])).max()))
    print('amp', amp, 'max dx', round(mx,2), 'max slope', round(ms,3))
    rows.append(np.hstack(tiles_t))
    rows.append(np.hstack(tiles_b))
cv2.imwrite(f'{OUT}/amp_sweep.png', np.vstack(rows))
