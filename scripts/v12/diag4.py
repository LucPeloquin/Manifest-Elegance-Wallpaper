import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
lum = p.mean(2)
# line contrast vs neighboring rows
for y in [36]:
    base = (lum[y-4] + lum[y+4]) / 2
    diff = lum[y] - base
    xs = np.nonzero(diff > 8)[0]
    print('line xs', xs.min(), xs.max(), 'count', len(xs))
    # segments
    segs=[]
    start=xs[0]; prev=xs[0]
    for x in xs[1:]:
        if x>prev+3:
            segs.append((start, prev)); start=x
        prev=x
    segs.append((start, prev))
    print('segments', segs)

# full image small preview
cv2.imwrite('/workspace/manifest/v12/v10_small.png', cv2.resize(p.astype(np.uint8), (960,540)))
