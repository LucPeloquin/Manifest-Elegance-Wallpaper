import numpy as np, cv2, subprocess, os

OUT = '/workspace/manifest/v12'
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
glow = np.load(f'{OUT}/glow_hp.npy').astype(np.float32)
static = p - glow
np.save(f'{OUT}/glow.npy', glow)
np.save(f'{OUT}/static.npy', static)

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

AMP = 42.0  # v11 used 15.0
N = 240
FPS = 30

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
    moved = cv2.remap(
        glow,
        (xs - dx).astype(np.float32),
        ys,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return static + moved, dx

mp4 = f'{OUT}/manifest_wisps_loop.mp4'
cmd = [
    'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS),
    '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', '12',
    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mp4,
]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
mx = 0.0
os.makedirs(f'{OUT}/frames', exist_ok=True)
for i in range(N):
    out, dx = render(2 * np.pi * i / N)
    mx = max(mx, float(np.abs(dx).max()))
    frame = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    proc.stdin.write(frame.tobytes())
    if i % 30 == 0:
        cv2.imwrite(f'{OUT}/frames/f{i:03d}.png', frame)
proc.stdin.close()
err = proc.stderr.read().decode()
rc = proc.wait()
print('ffmpeg', rc)
if rc:
    print(err[-2000:])
print('max abs dx', mx)

gif = f'{OUT}/manifest_wisps_loop.gif'
pal = f'{OUT}/palette.png'
subprocess.check_call(['ffmpeg', '-y', '-i', mp4, '-vf', 'fps=15,scale=960:540:flags=lanczos,palettegen=stats_mode=diff', pal], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
subprocess.check_call(['ffmpeg', '-y', '-i', mp4, '-i', pal, '-lavfi', 'fps=15,scale=960:540:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4', gif], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('wrote', mp4, gif)
