import numpy as np, cv2
p=cv2.imread('v10/preview_0440.png').astype(np.float32)
g=np.load('v12/glow_hp.npy'); s=np.load('v12/static.npy')
H,W=1080,1920
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
TOP_ATTACH=148.0; BOT_ATTACH=916.0
d_top=np.clip((TOP_ATTACH-ys)/TOP_ATTACH,0,1)
d_bot=np.clip((ys-BOT_ATTACH)/(H-1-BOT_ATTACH),0,1)
d=np.where(ys<540,d_top,d_bot)
env=d*d*(3-2*d)
col=np.clip((xs-700)/30,0,1)*np.clip((1220-xs)/30,0,1)
vert=((ys<TOP_ATTACH)|(ys>BOT_ATTACH)).astype(np.float32)
env=env*col*vert
AMP=42.0
def wave(phase, extra):
    return (0.62*np.sin(2*np.pi*1.05*d - phase + extra[0])+0.30*np.sin(2*np.pi*1.85*d + phase + extra[1])+0.28*np.sin(phase + extra[2]))
def raw(phase):
    top=wave(phase,(0.0,1.15,0.35)); bot=wave(phase,(2.05,0.25,1.85))
    return (env*np.where(ys<540,top,bot)*AMP).astype(np.float32)
d0=raw(0)
print('v12 phase0 max', np.abs(d0).max())
mx=[]
for i in range(240):
    dx=raw(2*np.pi*i/240)
    mx.append(float(np.abs(dx).max()))
print('v12 max abs', max(mx), 'min of max', min(mx), 'argmin', int(np.argmin(mx)))
cmax=[]
for i in range(240):
    dx=raw(2*np.pi*i/240)-d0
    cmax.append(float(np.abs(dx).max()))
print('centered max abs from approved', max(cmax), 'at', int(np.argmax(cmax)))
for y in [0,40,80,120,1079,1040,1000,950]:
    vals=[float((raw(2*np.pi*i/240)-d0)[y,960]) for i in range(240)]
    v12=[float(raw(2*np.pi*i/240)[y,960]) for i in range(240)]
    print('y',y,'centered range',round(min(vals),1),round(max(vals),1),'span',round(max(vals)-min(vals),1),'| v12 range',round(min(v12),1),round(max(v12),1))
