import numpy as np, cv2

p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
glow = np.load('/workspace/manifest/v12/glow.npy')
static = p - glow
H, W = p.shape[:2]
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)

TOP_ATTACH = 148.0
BOT_ATTACH = 916.0
d_top = np.clip((TOP_ATTACH - ys) / TOP_ATTACH, 0, 1)
d_bot = np.clip((ys - BOT_ATTACH) / (H - 1 - BOT_ATTACH), 0, 1)
d = np.where(ys < 540, d_top, d_bot)
env = d * d * (3 - 2 * d)
# full strength across beam and a margin so shifted glow is not clipped by envelope
col = np.clip((xs - 700) / 30, 0, 1) * np.clip((1220 - xs) / 30, 0, 1)
vert = ((ys < TOP_ATTACH) | (ys > BOT_ATTACH)).astype(np.float32)
env = env * col * vert

AMP = 42.0

def wave(phase, extra):
    return (
        0.62 * np.sin(2 * np.pi * 1.05 * d - phase + extra[0])
        + 0.30 * np.sin(2 * np.pi * 1.85 * d + phase + extra[1])
        + 0.28 * np.sin(phase + extra[2])
    )

def displacement(phase):
    top = wave(phase, (0.0, 1.15, 0.35))
    bot = wave(phase, (2.05, 0.25, 1.85))
    w = np.where(ys < 540, top, bot)
    return (env * AMP * w).astype(np.float32)

def render(phase):
    dx = displacement(phase)
    moved = cv2.remap(glow, (xs - dx).astype(np.float32), ys, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out = static + moved
    return out, dx

mx = 0
for i in range(240):
    dx = displacement(2*np.pi*i/240)
    mx = max(mx, float(np.abs(dx).max()))
print('max abs dx', mx)
for y in [0, 40, 80, 1079, 1000]:
    vals = [float(displacement(2*np.pi*i/240)[y, 955]) for i in range(240)]
    print('y', y, 'span', round(max(vals)-min(vals), 2), 'min', round(min(vals),2), 'max', round(max(vals),2))

for i in [0, 40, 60, 90, 120, 180]:
    out, dx = render(2*np.pi*i/240)
    out8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    cv2.imwrite(f'/workspace/manifest/v12/test_top_{i}.png', cv2.resize(out8[0:170, 680:1240], None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(f'/workspace/manifest/v12/test_bot_{i}.png', cv2.resize(out8[900:1080, 680:1240], None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST))
    diff = np.abs(out - p).max(2)
    cv2.imwrite(f'/workspace/manifest/v12/test_diff_top_{i}.png', cv2.resize(np.clip(diff[0:170, 680:1240]*4, 0, 255).astype(np.uint8), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(f'/workspace/manifest/v12/test_diff_bot_{i}.png', cv2.resize(np.clip(diff[900:1080, 680:1240]*4, 0, 255).astype(np.uint8), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST))
    print(i, 'clip lo', int((out < -0.5).sum()), 'clip hi', int((out > 255.5).sum()), 'maxdx', round(float(np.abs(dx).max()),2))
