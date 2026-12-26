import numpy as np, cv2, subprocess, os

OUT = '/workspace/manifest/v12'
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
glow = np.load(f'{OUT}/glow_hp.npy').astype(np.float32)
static = p - glow
H, W = p.shape[:2]
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
TOP_ATTACH = 148.0
BOT_ATTACH = 916.0
d_top = np.clip((TOP_ATTACH - ys) / TOP_ATTACH, 0, 1)
d_bot = np.clip((ys - BOT_ATTACH) / (H - 1 - BOT_ATTACH), 0, 1)
d = np.where(ys < 540, d_top, d_bot)
env = d * d * (3 - 2 * d)
col = np.clip((xs - 700) / 30, 0, 1) * np.clip((1220 - xs) / 30, 0, 1)
vert = ((ys < TOP_ATTACH) | (ys > BOT_ATTACH)).astype(np.float32)
env = env * col * vert
AMP = 42.0
N = 240

def wave(phase, extra):
    return (
        0.62 * np.sin(2 * np.pi * 1.05 * d - phase + extra[0])
        + 0.30 * np.sin(2 * np.pi * 1.85 * d + phase + extra[1])
        + 0.28 * np.sin(phase + extra[2])
    )

def displacement(phase):
    top = wave(phase, (0.0, 1.15, 0.35))
    bot = wave(phase, (2.05, 0.25, 1.85))
    return (env * np.where(ys < 540, top, bot) * AMP).astype(np.float32)

seq = f'{OUT}/seq'
os.makedirs(seq, exist_ok=True)
for i in range(N):
    dx = displacement(2 * np.pi * i / N)
    moved = cv2.remap(glow, (xs - dx).astype(np.float32), ys, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    frame = np.clip(np.rint(static + moved), 0, 255).astype(np.uint8)
    cv2.imwrite(f'{seq}/f{i:03d}.png', frame)
print('frames written')
