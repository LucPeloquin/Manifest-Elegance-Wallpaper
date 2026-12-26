
import numpy as np, cv2, subprocess, os

OUT = '/workspace/manifest/v15'
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
bg = np.clip(np.load(f'{OUT}/bg_clean.npy').astype(np.float32), 0, 255)
filled = np.load(f'{OUT}/filled_mask.npy')
H, W = p.shape[:2]
filled = filled.copy()
filled[148:920, :] = False
bg = np.where(filled[..., None], bg, p)

residual = p - bg
# Grain-free flame: smooth mostly along the flame, light horizontal smoothing so thin filaments survive.
m0 = filled.astype(np.float32)
m0[148:920, :] = 0
num = cv2.GaussianBlur(residual * m0[..., None], (0, 0), sigmaX=2.2, sigmaY=4.0)
den = cv2.GaussianBlur(m0, (0, 0), sigmaX=2.2, sigmaY=4.0)
flame = num / np.maximum(den, 1e-3)[..., None]
mask = np.clip(cv2.GaussianBlur(m0, (0, 0), 1.0), 0, 1)
mask = np.where(m0 > 0, 1.0, mask).astype(np.float32)
mask[148:920, :] = 0
flame = flame * mask[..., None]
np.save(f'{OUT}/flame_layer.npy', flame)
np.save(f'{OUT}/background_plate.npy', bg)

ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
TOP_ATTACH = 148.0
BOT_ATTACH = 919.0
d_top = np.clip((TOP_ATTACH - ys) / TOP_ATTACH, 0, 1)
d_bot = np.clip((ys - BOT_ATTACH) / (H - 1 - BOT_ATTACH), 0, 1)
d = np.where(ys < 540, d_top, d_bot).astype(np.float32)
# Bend grows toward the tip, zero at the bracelet so the flame stays attached.
env = d * d * (3 - 2 * d)
col = np.clip((xs - 700) / 30, 0, 1) * np.clip((1220 - xs) / 30, 0, 1)
vert = ((ys <= TOP_ATTACH) | (ys >= BOT_ATTACH)).astype(np.float32)
env = (env * col * vert).astype(np.float32)

N = 240
FPS = 30
AMP = 58.0

def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)

KT = [0.0, 0.14, 0.30, 0.46, 0.62, 0.78, 0.90, 1.0]
KV = [0.0, 1.0, -1.0, 0.90, -0.85, 0.0, 0.0, 0.0]

def curve(u):
    u = np.asarray(u, dtype=np.float64)
    out = np.zeros_like(u)
    for k in range(len(KT) - 1):
        t0, t1 = KT[k], KT[k + 1]
        m = (u >= t0) & ((u <= t1) if k == len(KT) - 2 else (u < t1))
        a = (u[m] - t0) / (t1 - t0)
        s = 0.5 - 0.5 * np.cos(np.pi * a)
        out[m] = KV[k] * (1 - s) + KV[k + 1] * s
    return out

LEAD = 0.030

def displacement(i):
    u = i / N
    top = curve(u - LEAD * d_top)
    bot = curve(u - LEAD * d_bot - 0.025)
    sig = np.where(ys < 540, top, bot)
    if i == 0 or i == N - 1:
        sig = np.zeros_like(sig)
    return (env * AMP * sig).astype(np.float32)

def render(i):
    dx = displacement(i)
    moved = cv2.remap(
        flame,
        (xs - dx).astype(np.float32),
        ys,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return bg + moved, dx

seq = f'{OUT}/seq'
os.makedirs(seq, exist_ok=True)
clip_lo = clip_hi = 0
mx = 0
for i in range(N):
    out, dx = render(i)
    mx = max(mx, float(np.abs(dx).max()))
    clip_lo += int((out < -0.5).sum())
    clip_hi += int((out > 255.5).sum())
    frame = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    cv2.imwrite(f'{seq}/f{i:03d}.png', frame)

f0 = cv2.imread(f'{seq}/f000.png')
v10 = cv2.imread('/workspace/manifest/v10/preview_0440.png')
diff = np.abs(f0.astype(np.int16) - v10.astype(np.int16))
print('max abs dx', round(mx, 3))
print('frame0 vs v10 max', int(diff.max()), 'mean', float(diff.mean()), 'p99', float(np.percentile(diff, 99)))
print('clip lo', clip_lo, 'clip hi', clip_hi)
fend = cv2.imread(f'{seq}/f239.png')
print('frame239 vs frame0 max', int(np.abs(fend.astype(np.int16)-f0.astype(np.int16)).max()))
