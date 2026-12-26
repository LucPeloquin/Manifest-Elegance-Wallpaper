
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

def make_raw(kind, amp):
    def raw(phase):
        if kind=='orig':
            top=(0.62*np.sin(2*np.pi*1.05*d - phase)+0.30*np.sin(2*np.pi*1.85*d + phase + 1.15)+0.28*np.sin(phase + 0.35))
            bot=(0.62*np.sin(2*np.pi*1.05*d - phase + 2.05)+0.30*np.sin(2*np.pi*1.85*d + phase + 0.25)+0.28*np.sin(phase + 1.85))
        elif kind=='low':
            top=(0.85*np.sin(2*np.pi*0.55*d - phase)+0.25*np.sin(phase + 0.4))
            bot=(0.85*np.sin(2*np.pi*0.55*d - phase + 1.7)+0.25*np.sin(phase + 1.9))
        elif kind=='mid':
            top=(0.80*np.sin(2*np.pi*0.75*d - phase)+0.22*np.sin(2*np.pi*1.2*d + phase + 0.8)+0.18*np.sin(phase+0.3))
            bot=(0.80*np.sin(2*np.pi*0.75*d - phase + 1.8)+0.22*np.sin(2*np.pi*1.2*d + phase + 0.2)+0.18*np.sin(phase+1.7))
        elif kind=='sway':
            # smooth bend: displacement grows toward the free end, oscillates, slight traveling phase via second harmonic
            top=np.sin(phase) * (0.75 + 0.25*np.sin(2*np.pi*0.5*d)) + 0.35*np.sin(2*phase + 0.6)*np.sin(2*np.pi*0.7*d)
            bot=np.sin(phase+1.3) * (0.75 + 0.25*np.sin(2*np.pi*0.5*d + 0.4)) + 0.35*np.sin(2*phase + 1.8)*np.sin(2*np.pi*0.7*d + 0.5)
        w=np.where(ys<540, top, bot)
        return (env*w*amp).astype(np.float32)
    return raw

def render(dx):
    moved=cv2.remap(glow,(xs-dx).astype(np.float32),ys,interpolation=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return np.clip(np.rint(static+moved),0,255).astype(np.uint8)

rows=[]
for kind, amp in [('low', 36), ('low', 48), ('mid', 34), ('sway', 40)]:
    raw=make_raw(kind, amp)
    d0=raw(0.0)
    mx=0; ms=0
    for i in range(240):
        dx=raw(2*np.pi*i/240)-d0
        mx=max(mx, float(np.abs(dx).max()))
        ms=max(ms, float(np.abs(np.diff(dx[:148,960])).max()), float(np.abs(np.diff(dx[916:,960])).max()))
    print(kind, amp, 'max dx', round(mx,2), 'max slope', round(ms,3), 'phase0', round(float(np.abs(d0).max()),2))
    tiles=[]
    for i in [0,40,80,120,160,200]:
        dx=raw(2*np.pi*i/240)-d0
        fr=render(dx)
        t=cv2.resize(fr[0:155,760:1160], None, fx=0.85, fy=0.85)
        b=cv2.resize(fr[910:1080,760:1160], None, fx=0.85, fy=0.85)
        cv2.putText(t, f'{kind}{amp} {i}', (4,16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
        tiles.append(np.vstack([t,b]))
    rows.append(np.hstack(tiles))
cv2.imwrite(f'{OUT}/wave_sweep.png', np.vstack(rows))
