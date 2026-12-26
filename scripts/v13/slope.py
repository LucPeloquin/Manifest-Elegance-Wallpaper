
import numpy as np
H,W=1080,1920
ys=np.arange(H,dtype=np.float32)
# displacement depends on y and x through col envelope. Evaluate at x=960 where col=1
def fields(amp, top_attach, bot_attach, extras, xcol):
    d_top=np.clip((top_attach-ys)/top_attach,0,1)
    d_bot=np.clip((ys-bot_attach)/(H-1-bot_attach),0,1)
    d=np.where(ys<540,d_top,d_bot)
    env=d*d*(3-2*d)
    vert=((ys<top_attach)|(ys>bot_attach)).astype(np.float32)
    env=env*vert
    def wave(phase, extra):
        return (0.62*np.sin(2*np.pi*1.05*d - phase + extra[0])+0.30*np.sin(2*np.pi*1.85*d + phase + extra[1])+0.28*np.sin(phase + extra[2]))
    def raw(phase):
        top=wave(phase, extras[0]); bot=wave(phase, extras[1])
        return env*np.where(ys<540,top,bot)*amp
    return raw

raw=fields(42.0,148.0,916.0,[(0.0,1.15,0.35),(2.05,0.25,1.85)],None)
d0=raw(0)
raw11=fields(15.0,150.0,913.0,[(0.0,1.15,0.35),(2.05,0.25,1.85)],None)
d011=raw11(0)

def prof(raw, d0, i, y0,y1):
    dx=raw(2*np.pi*i/240)-d0
    return dx[y0:y1]

for label,rawf,base in [('v13c',raw,d0),('v11',raw11,d011)]:
    print('==',label)
    for i in range(0,240,20):
        dx=rawf(2*np.pi*i/240)-base
        # slope per pixel
        st=np.diff(dx[0:148])
        sb=np.diff(dx[916:1080])
        print(i,'top max|dx|',round(float(np.abs(dx[0:148]).max()),1),'top max slope',round(float(np.abs(st).max()),3),
              'bot max|dx|',round(float(np.abs(dx[916:]).max()),1),'bot max slope',round(float(np.abs(sb).max()),3))

print('bottom profile centered extreme')
for i in [80,100,120,140]:
    dx=raw(2*np.pi*i/240)-d0
    vals=[round(float(dx[y]),1) for y in range(916,1080,8)]
    print(i, vals)
print('v12 uncentered bottom profile')
for i in [0,40,80,120,160,200]:
    dx=raw(2*np.pi*i/240)
    vals=[round(float(dx[y]),1) for y in range(916,1080,8)]
    print(i, vals)
