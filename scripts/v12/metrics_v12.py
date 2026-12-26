import numpy as np, cv2

p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)

def iter_frames(path):
    cap = cv2.VideoCapture(path)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        yield fr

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
    'right design': (slice(0, 1080), slice(1240, 1920)),
}

def centroid_x(frame, y, x0=820, x1=1120):
    row = frame[y, x0:x1].astype(np.float32).mean(1)
    base = np.percentile(row, 20)
    w = np.clip(row - base, 0, None)
    if w.sum() < 1:
        return np.nan
    xs = np.arange(x0, x1)
    return float((w * xs).sum() / w.sum())

for label, path in [('v12', '/workspace/manifest/v12/manifest_wisps_loop.mp4'), ('v11', '/workspace/manifest/v11/manifest_wisps_loop.mp4')]:
    n = 0
    sums = {k: np.zeros(p.shape[:2], np.float64) for k in ['x']}
    sumsq = np.zeros(p.shape[:2], np.float64)
    best = -1
    best_score = -1
    best_frame = None
    prev = None
    first = None
    last = None
    steps = []
    cents = {y: [] for y in [8, 40, 80, 1040, 1070]}
    maxchg = {k: 0.0 for k in regions}
    for fr in iter_frames(path):
        g = fr.astype(np.float32).mean(2)
        sumsq += g * g
        sums['x'] += g
        score = float(np.abs(fr.astype(np.float32) - p)[0:140, 820:1100].mean())
        if score > best_score:
            best_score = score
            best = n
            best_frame = fr.copy()
        if first is None:
            first = fr.copy()
        if prev is not None:
            steps.append(float(np.abs(fr.astype(np.float32) - prev.astype(np.float32)).mean()))
        prev = fr
        last = fr
        for y in cents:
            cents[y].append(centroid_x(fr, y))
        if n % 8 == 0:
            d = np.abs(fr.astype(np.float32) - p)
            for k, sl in regions.items():
                maxchg[k] = max(maxchg[k], float(d[sl].max()))
        n += 1
    mean = sums['x'] / n
    tvar = np.sqrt(np.maximum(sumsq / n - mean * mean, 0))
    dlt = best_frame.astype(np.float32) - p
    signed = dlt.mean(2)
    print('==', label, 'frames', n, 'best', best)
    for name, sl in regions.items():
        print(name,
              'mean abs', round(float(np.abs(dlt[sl]).mean()), 3),
              'tvar', round(float(tvar[sl].mean()), 3),
              'hp std', round(float(hp(signed)[sl].std()), 3),
              'corr hp/bg', round(corr(hp(signed)[sl], hp(p.mean(2))[sl]), 3),
              'max', round(maxchg[name], 2))
    seam = float(np.abs(last.astype(np.float32) - first.astype(np.float32)).mean())
    print('seam', round(seam, 4), 'median step', round(float(np.median(steps)), 4), 'max step', round(max(steps), 4))
    for y, cs in cents.items():
        print('centroid span y', y, round(float(np.nanmax(cs) - np.nanmin(cs)), 2))
