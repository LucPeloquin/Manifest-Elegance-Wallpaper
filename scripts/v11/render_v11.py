import cv2, numpy as np, os

OUT = '/workspace/manifest/v11'
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
mov = np.load(os.path.join(OUT, 'mov_mask_3_14.npy')).astype(np.float32)
H, W = p.shape[:2]
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)

# Moving layer: extracted beam glow, limited to the vertical beams.
m = np.zeros((H, W), np.float32)
m[0:153, 748:1172] = 1
m[911:H, 748:1172] = 1
m = cv2.GaussianBlur(m, (0, 0), 1.6)
m[153:911] = 0
layer = mov * m[:, :, None]

# Attachment rows: displacement is zero on the bracelet side.
TOP_ATTACH = 150.0
BOT_ATTACH = 913.0

d_top = np.clip((TOP_ATTACH - ys) / TOP_ATTACH, 0, 1)
d_bot = np.clip((ys - BOT_ATTACH) / (H - 1 - BOT_ATTACH), 0, 1)
d = np.where(ys < 540, d_top, d_bot)
env = d * d * (3 - 2 * d)
# keep full strength across the beam, fade only outside it
col = np.clip((xs - 742) / 16, 0, 1) * np.clip((1178 - xs) / 16, 0, 1)
vert = ((ys < TOP_ATTACH) | (ys > BOT_ATTACH)).astype(np.float32)
env = env * col * vert

AMP = 15.0

def displacement(phase):
    # Traveling ripple along the beam plus a slow whole-beam sway.
    # Integer spatial cycles are not required; phase is periodic in time.
    top = (
        0.62 * np.sin(2 * np.pi * 1.05 * d - phase)
        + 0.30 * np.sin(2 * np.pi * 1.85 * d + phase + 1.15)
        + 0.28 * np.sin(phase + 0.35)
    )
    bot = (
        0.62 * np.sin(2 * np.pi * 1.05 * d - phase + 2.05)
        + 0.30 * np.sin(2 * np.pi * 1.85 * d + phase + 0.25)
        + 0.28 * np.sin(phase + 1.85)
    )
    w = np.where(ys < 540, top, bot)
    dx = (env * AMP * w).astype(np.float32)
    return dx

def render(phase):
    dx = displacement(phase)
    moved = cv2.remap(
        layer,
        (xs - dx).astype(np.float32),
        ys,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    out = p - layer + moved
    return out, dx

if __name__ == '__main__':
    os.makedirs(os.path.join(OUT, 'frames'), exist_ok=True)
    FPS = 30
    SECONDS = 8
    N = FPS * SECONDS
    prev = None
    max_step = 0
    clip_lo = clip_hi = 0
    outside_max = 0
    # static mask: everything outside the animated beam boxes
    static = np.ones((H, W), bool)
    static[0:152, 740:1180] = False
    static[912:H, 740:1180] = False
    for i in range(N):
        phase = 2 * np.pi * i / N
        out, dx = render(phase)
        clip_lo += int((out < -0.5).sum())
        clip_hi += int((out > 255.5).sum())
        out8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)
        diff = np.abs(out8.astype(np.int16) - np.clip(np.rint(p), 0, 255).astype(np.int16))
        outside_max = max(outside_max, int(diff[static].max()))
        if prev is not None:
            max_step = max(max_step, int(np.abs(out8.astype(np.int16) - prev).max()))
        prev = out8
        cv2.imwrite(os.path.join(OUT, 'frames', f'f_{i:04d}.png'), out8)
    # loop closure: frame N equals frame 0
    out0, _ = render(0)
    outN, _ = render(2 * np.pi)
    print('frames', N)
    print('loop closure max', float(np.abs(out0 - outN).max()))
    print('clip lo', clip_lo, 'clip hi', clip_hi)
    print('outside beam max diff', outside_max)
    print('max consecutive pixel step', max_step)
    print('max dx', float(np.abs(displacement(1.2)).max()))
