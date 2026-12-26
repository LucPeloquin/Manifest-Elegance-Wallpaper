
import numpy as np, cv2
g=np.load('/workspace/manifest/v12/glow_hp.npy')
H,W=1080,1920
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
def wave(phase, extra):
    return (0.62*np.sin(2*np.pi*1.05*d - phase + extra[0])+0.30*np.sin(2*np.pi*1.85*d + phase + extra[1])+0.28*np.sin(phase + extra[2]))
def raw(phase, amp=AMP):
    top=wave(phase,(0.0,1.15,0.35)); bot=wave(phase,(2.05,0.25,1.85))
    return (env*np.where(ys<540,top,bot)*amp).astype(np.float32)

# weight by glow magnitude so we measure beam pixels
wt=np.abs(g).mean(2)
wt=wt/wt.sum()
rows=[]
for i in range(240):
    ph=2*np.pi*i/240
    dx=raw(ph)
    rms=float(np.sqrt((wt*dx*dx).sum()))
    rows.append((i, rms, float(np.abs(dx).max())))
rows_sorted=sorted(rows, key=lambda r:r[1])
print('closest phases by glow-weighted rms:')
for r in rows_sorted[:8]:
    print(r)
print('phase0', rows[0])

d0=raw(0)
print('--- centered on phase 0 ---')
for y in [0,20,40,60,80,100,120,140,1079,1060,1040,1020,1000,980,960,940,920]:
    vals=[float((raw(2*np.pi*i/240)-d0)[y,960]) for i in range(240)]
    print('y',y,'range',round(min(vals),1),round(max(vals),1),'span',round(max(vals)-min(vals),1))

# v11 centered amplitude for comparison
print('--- v11 style amp 15 centered phase0 spans ---')
# reuse v12 geometry? v11 geometry differs slightly. compute with v11 params
TOP_ATTACH=150.0; BOT_ATTACH=913.0
d_top=np.clip((TOP_ATTACH-ys)/TOP_ATTACH,0,1)
d_bot=np.clip((ys-BOT_ATTACH)/(H-1-BOT_ATTACH),0,1)
d=np.where(ys<540,d_top,d_bot)
env=d*d*(3-2*d)
col=np.clip((xs-742)/16,0,1)*np.clip((1178-xs)/16,0,1)
vert=((ys<TOP_ATTACH)|(ys>BOT_ATTACH)).astype(np.float32)
env=(env*col*vert).astype(np.float32)
def raw11(phase):
    top=(0.62*np.sin(2*np.pi*1.05*d - phase)+0.30*np.sin(2*np.pi*1.85*d + phase + 1.15)+0.28*np.sin(phase + 0.35))
    bot=(0.62*np.sin(2*np.pi*1.05*d - phase + 2.05)+0.30*np.sin(2*np.pi*1.85*d + phase + 0.25)+0.28*np.sin(phase + 1.85))
    return (env*np.where(ys<540,top,bot)*15.0).astype(np.float32)
d0=raw11(0)
mx=0
for i in range(240):
    dx=raw11(2*np.pi*i/240)-d0
    mx=max(mx,float(np.abs(dx).max()))
print('v11 centered max abs dx', mx)
for y in [0,40,80,1079,1000]:
    vals=[float((raw11(2*np.pi*i/240)-d0)[y,955]) for i in range(240)]
    print('v11 y',y,'range',round(min(vals),1),round(max(vals),1),'span',round(max(vals)-min(vals),1))
