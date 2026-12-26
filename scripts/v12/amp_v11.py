import numpy as np
H,W=1080,1920
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
TOP_ATTACH=150.0
BOT_ATTACH=913.0
d_top = np.clip((TOP_ATTACH - ys) / TOP_ATTACH, 0, 1)
d_bot = np.clip((ys - BOT_ATTACH) / (H - 1 - BOT_ATTACH), 0, 1)
d = np.where(ys < 540, d_top, d_bot)
env = d * d * (3 - 2 * d)
col = np.clip((xs - 742) / 16, 0, 1) * np.clip((1178 - xs) / 16, 0, 1)
vert = ((ys < TOP_ATTACH) | (ys > BOT_ATTACH)).astype(np.float32)
env = env * col * vert
AMP=15.0

def displacement(phase):
    top = (0.62*np.sin(2*np.pi*1.05*d - phase)+0.30*np.sin(2*np.pi*1.85*d + phase + 1.15)+0.28*np.sin(phase + 0.35))
    bot = (0.62*np.sin(2*np.pi*1.05*d - phase + 2.05)+0.30*np.sin(2*np.pi*1.85*d + phase + 0.25)+0.28*np.sin(phase + 1.85))
    w = np.where(ys < 540, top, bot)
    return (env * AMP * w).astype(np.float32)

mx=0
for i in range(240):
    dx=displacement(2*np.pi*i/240)
    mx=max(mx, float(np.abs(dx).max()))
print('v11 max abs dx over loop', mx)
print('phase0 max', float(np.abs(displacement(0)).max()))
for y in [0, 40, 80, 1079, 1000]:
    vals=[float(displacement(2*np.pi*i/240)[y,955]) for i in range(240)]
    print('y', y, 'dx range', round(min(vals),2), round(max(vals),2), 'span', round(max(vals)-min(vals),2))
