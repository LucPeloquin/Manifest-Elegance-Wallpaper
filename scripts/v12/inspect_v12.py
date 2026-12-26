import numpy as np, cv2

p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)

def load(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    return frames

v12 = load('/workspace/manifest/v12/manifest_wisps_loop.mp4')
v11 = load('/workspace/manifest/v11/manifest_wisps_loop.mp4')
print('counts', len(v12), len(v11), v12[0].shape)

# contact sheet of decoded v12
idxs = list(range(0, 240, 30))
tops = [v12[i][0:175, 740:1180] for i in idxs]
bots = [v12[i][900:1080, 740:1180] for i in idxs]
sheet = np.concatenate([np.concatenate(tops, 1), np.concatenate(bots, 1)], 0)
cv2.imwrite('/workspace/manifest/v12/contact_beams.png', sheet)

tops11 = [v11[i][0:175, 740:1180] for i in idxs]
bots11 = [v11[i][900:1080, 740:1180] for i in idxs]
sheet11 = np.concatenate([np.concatenate(tops11, 1), np.concatenate(bots11, 1)], 0)
cv2.imwrite('/workspace/manifest/v12/contact_beams_v11.png', sheet11)

# mid-loop frame: largest beam change
scores = [float(np.abs(f.astype(np.float32) - p)[0:140, 820:1100].mean()) for f in v12]
mid = int(np.argmax(scores))
print('mid frame', mid, 'score', scores[mid])
diff = np.abs(v12[mid].astype(np.float32) - p).max(2)
dt = np.clip(diff[0:180, 680:1240] * 6, 0, 255).astype(np.uint8)
db = np.clip(diff[890:1080, 680:1240] * 6, 0, 255).astype(np.uint8)
cv2.imwrite('/workspace/manifest/v12/diff_mid_vs_v10_beams.png', np.concatenate([dt, db], 0))
cv2.imwrite('/workspace/manifest/v12/frame_mid.png', v12[mid])

scores11 = [float(np.abs(f.astype(np.float32) - p)[0:140, 820:1100].mean()) for f in v11]
mid11 = int(np.argmax(scores11))
diff11 = np.abs(v11[mid11].astype(np.float32) - p).max(2)
dt = np.clip(diff11[0:180, 680:1240] * 6, 0, 255).astype(np.uint8)
db = np.clip(diff11[890:1080, 680:1240] * 6, 0, 255).astype(np.uint8)
cv2.imwrite('/workspace/manifest/v12/diff_v11_vs_v10_beams.png', np.concatenate([dt, db], 0))
print('v11 mid', mid11)

def hp(a):
    return a - cv2.GaussianBlur(a, (0, 0), 1.2)

def corr(u, v):
    u = u.ravel() - u.mean(); v = v.ravel() - v.mean()
    den = np.sqrt((u*u).sum() * (v*v).sum())
    return float((u*v).sum() / den) if den else 0.0

regions = {
    'top L halo': (slice(0, 130), slice(700, 830)),
    'top R halo': (slice(0, 130), slice(1100, 1170)),
    'bot L halo': (slice(940, 1080), slice(700, 830)),
    'bot R halo': (slice(940, 1080), slice(1100, 1170)),
    'watch': (slice(220, 860), slice(700, 1220)),
    'left design': (slice(0, 1080), slice(0, 680)),
    'right design': (slice(0, 1080), slice(1240, 1920)),
}
for label, frames, dlt in [('v12', v12, v12[mid].astype(np.float32) - p), ('v11', v11, v11[mid11].astype(np.float32) - p)]:
    stack = np.stack([f.astype(np.float32) for f in frames])
    tvar = stack.std(0).mean(2)
    print('==', label)
    for name, sl in regions.items():
        signed = dlt.mean(2)
        print(name,
              'mean abs', round(float(np.abs(dlt[sl]).mean()), 3),
              'tvar', round(float(tvar[sl].mean()), 3),
              'hp std', round(float(hp(signed)[sl].std()), 3),
              'corr hp/bg', round(corr(hp(signed)[sl], hp(p.mean(2))[sl]), 3))

# loop seam: last to first vs typical consecutive
def mad(a, b):
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())
steps = [mad(v12[i], v12[i+1]) for i in range(len(v12)-1)]
print('seam', round(mad(v12[-1], v12[0]), 4), 'median step', round(float(np.median(steps)), 4), 'max step', round(max(steps), 4))

# unchanged regions exact?
for name, sl in [('watch', (slice(220, 860), slice(0, 1920))), ('left', (slice(0,1080), slice(0,680)))]:
    mx = max(float(np.abs(f.astype(np.float32) - p)[sl].max()) for f in v12[::10])
    print('max change', name, mx)

# amplitude proxy: horizontal shift of beam centroid per row
def centroid_x(frame, y, x0=820, x1=1120):
    row = frame[y, x0:x1].astype(np.float32).mean(1)
    base = np.percentile(row, 20)
    w = np.clip(row - base, 0, None)
    if w.sum() < 1:
        return np.nan
    xs = np.arange(x0, x1)
    return float((w * xs).sum() / w.sum())

for label, frames in [('v11', v11), ('v12', v12)]:
    for y in [8, 40, 80, 1040, 1070]:
        cs = [centroid_x(f, y) for f in frames]
        print(label, 'centroid span y', y, round(float(np.nanmax(cs) - np.nanmin(cs)), 2))
