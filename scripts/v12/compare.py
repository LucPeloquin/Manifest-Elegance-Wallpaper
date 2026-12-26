import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
H,W = p.shape[:2]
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

def wave(phase, extra):
    return (0.62*np.sin(2*np.pi*1.05*d - phase + extra[0])
            + 0.30*np.sin(2*np.pi*1.85*d + phase + extra[1])
            + 0.28*np.sin(phase + extra[2]))

def displacement(phase):
    top = wave(phase, (0.0, 1.15, 0.35))
    bot = wave(phase, (2.05, 0.25, 1.85))
    w = np.where(ys < 540, top, bot)
    return (env * AMP * w).astype(np.float32)

def render(glow, phase):
    static = p - glow
    dx = displacement(phase)
    moved = cv2.remap(glow, (xs - dx).astype(np.float32), ys, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return static + moved

# background mask: far from beam core. beam roughly x 860-1080
bgmask_top = np.zeros((H,W), bool)
bgmask_top[0:145, 740:840] = True
bgmask_top[0:145, 1095:1160] = True
bgmask_bot = np.zeros((H,W), bool)
bgmask_bot[930:1080, 740:840] = True
bgmask_bot[930:1080, 1095:1160] = True

for name in ['glow', 'glow_hp', 'glow_a0.35', 'glow_a0.5']:
    glow = np.load(f'/workspace/manifest/v12/{name}.npy')
    rows = []
    tiles_t, tiles_b = [], []
    for i in [0, 40, 60, 90, 120, 180]:
        out = render(glow, 2*np.pi*i/240)
        diff = np.abs(out-p).max(2)
        rows.append((i, round(float(diff[bgmask_top].mean()),3), round(float(diff[bgmask_bot].mean()),3), round(float(np.percentile(diff[bgmask_top],99)),2)))
        out8 = np.clip(np.rint(out),0,255).astype(np.uint8)
        tiles_t.append(out8[0:170,680:1240])
        tiles_b.append(out8[900:1080,680:1240])
    print(name, rows)
    sheet = np.concatenate([np.concatenate(tiles_t,1), np.concatenate(tiles_b,1)], 0)
    cv2.imwrite(f'/workspace/manifest/v12/cmp_{name}.png', cv2.resize(sheet, None, fx=0.55, fy=0.55, interpolation=cv2.INTER_AREA))
    out = render(glow, 2*np.pi*90/240)
    diff = np.abs(out-p).max(2)
    dt = np.clip(diff[0:170,680:1240]*5,0,255).astype(np.uint8)
    db = np.clip(diff[900:1080,680:1240]*5,0,255).astype(np.uint8)
    cv2.imwrite(f'/workspace/manifest/v12/cmpdiff_{name}.png', np.concatenate([dt, db], 0))
