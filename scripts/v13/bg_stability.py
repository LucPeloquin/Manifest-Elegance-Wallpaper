
import numpy as np, cv2

p = cv2.imread('/workspace/manifest/v10/preview_0440.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)
pc = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
g = np.load('/workspace/manifest/v13/glow.npy').astype(np.float32)
gm = np.abs(g).mean(2)
H, W = p.shape
yy, xx = np.mgrid[0:H, 0:W]

src = np.stack([cv2.imread(f'/workspace/manifest/v13/seq/f{i:03d}.png', cv2.IMREAD_GRAYSCALE).astype(np.float32) for i in range(240)])
print('src', src.shape)
f0 = cv2.imread('/workspace/manifest/v13/seq/f000.png')
v10 = cv2.imread('/workspace/manifest/v10/preview_0440.png')
print('frame0 identical', bool(np.array_equal(f0, v10)), 'max diff', int(np.abs(f0.astype(np.int16)-v10.astype(np.int16)).max()))

tvar = src.std(0)
rng = src.max(0) - src.min(0)

band = (yy < 150) | (yy > 920)
darklow = band & (p < 62) & (gm < 1.5)
outside = band & ((xx < 740) | (xx > 1150)) & (p < 80)
far = (yy > 220) & (yy < 860)

def report(name, mask, t=tvar, r=rng):
    n = int(mask.sum())
    print(name, 'n', n,
          'tvar mean', round(float(t[mask].mean()), 4),
          'p95', round(float(np.percentile(t[mask], 95)), 3),
          'max', round(float(t[mask].max()), 3),
          'range mean', round(float(r[mask].mean()), 3),
          'range p95', round(float(np.percentile(r[mask], 95)), 3),
          'range max', round(float(r[mask].max()), 3))

report('dark low-glow beside beams', darklow)
report('dark low-glow top L', darklow & (yy < 150) & (xx < 880))
report('dark low-glow top R', darklow & (yy < 150) & (xx > 1030))
report('dark low-glow bot L', darklow & (yy > 920) & (xx < 880))
report('dark low-glow bot R', darklow & (yy > 920) & (xx > 1030))
report('outside glow support', outside)
report('watch/center', far)

def hp(a):
    return a - cv2.GaussianBlur(a, (0, 0), 1.3)

h0 = hp(src[0])
for i in [30, 60, 90, 120, 150, 180, 210]:
    hi = hp(src[i])
    a = h0[darklow] - h0[darklow].mean()
    b = hi[darklow] - hi[darklow].mean()
    corr = float((a*b).sum() / np.sqrt((a*a).sum()*(b*b).sum()))
    mad = float(np.abs(src[i][darklow] - src[0][darklow]).mean())
    print('src frame', i, 'dark hp corr', round(corr, 5), 'mad', round(mad, 4))

# decoded
cap = cv2.VideoCapture('/workspace/manifest/v13/manifest_wisps_loop.mp4')
dec = []
while True:
    ok, fr = cap.read()
    if not ok:
        break
    dec.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32))
dec = np.stack(dec)
print('decoded', dec.shape)
dt = dec.std(0)
report('decoded dark low-glow', darklow, dt, dec.max(0)-dec.min(0))
err = np.abs(dec - src)
print('decode error darklow mean', round(float(err[:, darklow].mean()), 3), 'p95', round(float(np.percentile(err[:, darklow], 95)), 3), 'max', round(float(err[:, darklow].max()), 3))
print('decode error full mean', round(float(err.mean()), 3))
h0 = hp(dec[0])
for i in [60, 120, 180]:
    hi = hp(dec[i])
    a = h0[darklow] - h0[darklow].mean()
    b = hi[darklow] - hi[darklow].mean()
    corr = float((a*b).sum() / np.sqrt((a*a).sum()*(b*b).sum()))
    print('decoded frame', i, 'dark hp corr', round(corr, 5), 'mad', round(float(np.abs(dec[i][darklow]-dec[0][darklow]).mean()), 4))

# seam
print('source seam max', float(np.abs(src[-1]-src[0]).max()), 'mean', float(np.abs(src[-1]-src[0]).mean()))
print('source first step mean', float(np.abs(src[1]-src[0]).mean()))
print('decoded seam mean', float(np.abs(dec[-1]-dec[0]).mean()), 'decoded first step', float(np.abs(dec[1]-dec[0]).mean()))

# unchanged regions: diagonals, sides, hands
regions = {
    'left design': (slice(0,1080), slice(0,680)),
    'right design': (slice(0,1080), slice(1240,1920)),
    'watch': (slice(200,860), slice(700,1220)),
}
for name, sl in regions.items():
    m = np.zeros((H,W), bool)
    m[sl] = True
    print(name, 'max temporal range', float(rng[m].max()), 'max vs f0', float(np.abs(src[:, m] - src[0][m]).max()))

def centroid_x(frame, y, x0=780, x1=1140):
    row = frame[y, x0:x1]
    base = np.percentile(row, 20)
    w = np.clip(row - base, 0, None)
    xs = np.arange(x0, x1)
    return float((w * xs).sum() / w.sum()) if w.sum() else np.nan

v11 = []
cap = cv2.VideoCapture('/workspace/manifest/v11/manifest_wisps_loop.mp4')
while True:
    ok, fr = cap.read()
    if not ok: break
    v11.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32))
v11 = np.stack(v11)
print('v11 frames', len(v11))
for label, seq in [('v13', src), ('v11', v11)]:
    for y in [8, 40, 80, 1000, 1040, 1070]:
        cs = [centroid_x(f, y) for f in seq]
        print(label, 'centroid span y', y, round(float(np.nanmax(cs)-np.nanmin(cs)), 2))

# displacement amplitude comparison
print('v13 peak displacement from approved pose 60.90 px; v11 centered peak 24.92 px')
