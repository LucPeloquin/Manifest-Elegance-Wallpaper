
import numpy as np, cv2, subprocess, os

OUT = '/workspace/manifest/v13'
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
glow = np.load('/workspace/manifest/v12/glow_hp.npy').astype(np.float32)
static = p - glow
np.save(f'{OUT}/glow.npy', glow)
np.save(f'{OUT}/static.npy', static)

H, W = p.shape[:2]
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
TOP_ATTACH = 148.0
BOT_ATTACH = 916.0
d_top = np.clip((TOP_ATTACH - ys) / TOP_ATTACH, 0, 1)
d_bot = np.clip((ys - BOT_ATTACH) / (H - 1 - BOT_ATTACH), 0, 1)
d = np.where(ys < 540, d_top, d_bot).astype(np.float32)
env = d * d * (3 - 2 * d)
col = np.clip((xs - 700) / 30, 0, 1) * np.clip((1220 - xs) / 30, 0, 1)
vert = ((ys < TOP_ATTACH) | (ys > BOT_ATTACH)).astype(np.float32)
env = (env * col * vert).astype(np.float32)

# Lower spatial frequency than v12 so the larger travel stays a smooth wave
# instead of the zigzag the v12 waveform makes once it is centered.
AMP = 44.0
N = 240
FPS = 30

def raw(phase):
    top = 0.85 * np.sin(2 * np.pi * 0.55 * d - phase) + 0.25 * np.sin(phase + 0.4)
    bot = 0.85 * np.sin(2 * np.pi * 0.55 * d - phase + 1.7) + 0.25 * np.sin(phase + 1.9)
    return (env * np.where(ys < 540, top, bot) * AMP).astype(np.float32)

d0 = raw(0.0)

def displacement(phase):
    # Center on the approved pose: frame 0 has zero displacement.
    return raw(phase) - d0

def render(phase):
    dx = displacement(phase)
    moved = cv2.remap(
        glow,
        (xs - dx).astype(np.float32),
        ys,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return static + moved, dx

seq = f'{OUT}/seq'
os.makedirs(seq, exist_ok=True)
mx = 0.0
clip_lo = clip_hi = 0
for i in range(N):
    out, dx = render(2 * np.pi * i / N)
    mx = max(mx, float(np.abs(dx).max()))
    clip_lo += int((out < -0.5).sum())
    clip_hi += int((out > 255.5).sum())
    frame = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    cv2.imwrite(f'{seq}/f{i:03d}.png', frame)

f0 = cv2.imread(f'{seq}/f000.png')
v10 = cv2.imread('/workspace/manifest/v10/preview_0440.png')
diff = np.abs(f0.astype(np.int16) - v10.astype(np.int16))
print('max abs dx', round(mx, 3))
print('frame0 vs v10 max', int(diff.max()), 'mean', float(diff.mean()))
print('frame0 top beam max', int(diff[0:152, 750:1140].max()), 'bottom beam max', int(diff[912:1080, 750:1140].max()))
print('clip lo', clip_lo, 'clip hi', clip_hi)

mp4 = f'{OUT}/manifest_wisps_loop.mp4'
cmd = [
    'ffmpeg', '-y', '-framerate', str(FPS), '-i', f'{seq}/f%03d.png',
    '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', '10',
    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mp4,
]
subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

gif = f'{OUT}/manifest_wisps_loop.gif'
pal = f'{OUT}/palette.png'
subprocess.check_call(['ffmpeg', '-y', '-i', mp4, '-vf', 'fps=15,scale=960:540:flags=lanczos,palettegen=stats_mode=diff', pal], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
subprocess.check_call(['ffmpeg', '-y', '-i', mp4, '-i', pal, '-lavfi', 'fps=15,scale=960:540:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4', gif], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('wrote', mp4, gif)
