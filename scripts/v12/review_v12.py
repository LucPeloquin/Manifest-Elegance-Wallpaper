import numpy as np, cv2

p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)

def frames(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    return out

v12 = frames('/workspace/manifest/v12/manifest_wisps_loop.mp4')
v11 = frames('/workspace/manifest/v11/manifest_wisps_loop.mp4')
idxs = list(range(0, 240, 30))
sheet = np.concatenate([
    np.concatenate([v12[i][0:175, 740:1180] for i in idxs], 1),
    np.concatenate([v12[i][900:1080, 740:1180] for i in idxs], 1),
], 0)
cv2.imwrite('/workspace/manifest/v12/contact_beams.png', sheet)
sheet11 = np.concatenate([
    np.concatenate([v11[i][0:175, 740:1180] for i in idxs], 1),
    np.concatenate([v11[i][900:1080, 740:1180] for i in idxs], 1),
], 0)
cv2.imwrite('/workspace/manifest/v12/contact_beams_v11.png', sheet11)

def best_idx(seq):
    scores = [float(np.abs(f.astype(np.float32) - p)[0:140, 820:1100].mean()) for f in seq]
    return int(np.argmax(scores)), scores

mid, scores = best_idx(v12)
mid11, _ = best_idx(v11)
print('mid', mid, 'v11 mid', mid11)

def diff_img(fr, path):
    diff = np.abs(fr.astype(np.float32) - p).max(2)
    dt = np.clip(diff[0:180, 680:1240] * 6, 0, 255).astype(np.uint8)
    db = np.clip(diff[890:1080, 680:1240] * 6, 0, 255).astype(np.uint8)
    cv2.imwrite(path, np.concatenate([dt, db], 0))

diff_img(v12[mid], '/workspace/manifest/v12/diff_mid_vs_v10_beams.png')
diff_img(v11[mid11], '/workspace/manifest/v12/diff_v11_vs_v10_beams.png')
# source png mid, no codec
src = cv2.imread(f'/workspace/manifest/v12/seq/f{mid:03d}.png').astype(np.float32)
diff_img(src, '/workspace/manifest/v12/diff_mid_source_vs_v10_beams.png')
cv2.imwrite('/workspace/manifest/v12/frame_mid.png', v12[mid])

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
    'watch': (slice(220, 860), slice(0, 1920)),
    'left design': (slice(0, 1080), slice(0, 680)),
}

def stats(label, seq, mid):
    acc = np.zeros(p.shape[:2], np.float64)
    acc2 = np.zeros(p.shape[:2], np.float64)
    for f in seq:
        g = f.astype(np.float32).mean(2)
        acc += g
        acc2 += g*g
    n = len(seq)
    tvar = np.sqrt(np.maximum(acc2/n - (acc/n)**2, 0))
    dlt = seq[mid].astype(np.float32) - p
    signed = dlt.mean(2)
    print('==', label, 'n', n)
    for name, sl in regions.items():
        print(name, 'mean abs', round(float(np.abs(dlt[sl]).mean()), 3),
              'tvar', round(float(tvar[sl].mean()), 3),
              'hp', round(float(hp(signed)[sl].std()), 3),
              'corr', round(corr(hp(signed)[sl], hp(p.mean(2))[sl]), 3))
    seam = float(np.abs(seq[-1].astype(np.float32) - seq[0].astype(np.float32)).mean())
    step = float(np.abs(seq[1].astype(np.float32) - seq[0].astype(np.float32)).mean())
    print('seam', round(seam, 4), 'first step', round(step, 4))

stats('v12 decoded', v12, mid)
stats('v11 decoded', v11, mid11)

src_seq = [cv2.imread(f'/workspace/manifest/v12/seq/f{i:03d}.png') for i in range(0, 240, 2)]
# map mid to sampled? use nearest even
src_mid = cv2.imread(f'/workspace/manifest/v12/seq/f{mid:03d}.png')
stats('v12 source sampled', src_seq, 0)
dlt = src_mid.astype(np.float32) - p
print('source mid watch mean abs', round(float(np.abs(dlt)[220:860].mean()), 4))
for name, sl in regions.items():
    signed = dlt.mean(2)
    print('source', name, 'mean abs', round(float(np.abs(dlt[sl]).mean()), 3),
          'hp', round(float(hp(signed)[sl].std()), 3),
          'corr', round(corr(hp(signed)[sl], hp(p.mean(2))[sl]), 3))

# source seam
s0 = cv2.imread('/workspace/manifest/v12/seq/f000.png').astype(np.float32)
s1 = cv2.imread('/workspace/manifest/v12/seq/f001.png').astype(np.float32)
s239 = cv2.imread('/workspace/manifest/v12/seq/f239.png').astype(np.float32)
print('source seam', round(float(np.abs(s239-s0).mean()), 4), 'source step', round(float(np.abs(s1-s0).mean()), 4))

def centroid_x(frame, y, x0=820, x1=1120):
    row = frame[y, x0:x1].astype(np.float32).mean(1)
    base = np.percentile(row, 20)
    w = np.clip(row - base, 0, None)
    xs = np.arange(x0, x1)
    return float((w * xs).sum() / w.sum()) if w.sum() else np.nan

for label, seq in [('v11', v11), ('v12', v12)]:
    for y in [8, 40, 80, 1040, 1070]:
        cs = [centroid_x(f, y) for f in seq]
        print(label, 'centroid span y', y, round(float(np.nanmax(cs)-np.nanmin(cs)), 2))
