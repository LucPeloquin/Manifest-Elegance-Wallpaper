import numpy as np, cv2, os
import render_v8 as V
import render_v4b as R

os.makedirs('preview_frames', exist_ok=True)
os.makedirs('demo_frames', exist_ok=True)

for m in range(720):
    h = m // 60; mi = m % 60
    p = V.render(*V.angles(h, mi))
    crop = p[400:650, 840:1070]
    cv2.imwrite(f'preview_frames/m_{m:03d}.webp', crop, [cv2.IMWRITE_WEBP_QUALITY, 95])

for i in range(36):
    m = i * 20
    h = m // 60; mi = m % 60
    p = V.render(*V.angles(h, mi)).copy()
    cv2.rectangle(p, (0, 0), (760, 70), (0, 0, 0), -1)
    cv2.putText(p, 'DEMO LOOP - not a live clock', (24, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (235, 235, 235), 2, cv2.LINE_AA)
    cv2.putText(p, f'step {h:02d}:{mi:02d}', (24, 1050), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2, cv2.LINE_AA)
    cv2.imwrite(f'demo_frames/f_{i:03d}.png', p)
print('frames done')

# Side-by-side: the two sprites upright, same scale, with lengths marked.
bg = np.full_like(R.M, 70)
def comp(c, a): return c * a[:, :, None] + bg * (1 - a[:, :, None])
short_s = comp(V.SHORT_COL, V.SHORT_A)
long_s = comp(V.LONG_COL, V.LONG_A)
PIV = R.PIV
def tile(img, label, sub, tip_v):
    x0, x1, y0, y1 = 915, 995, 425, 560
    t = cv2.resize(np.clip(img[y0:y1, x0:x1], 0, 255).astype(np.uint8), None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    t = cv2.copyMakeBorder(t, 80, 0, 0, 90, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(t, label, (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(t, sub, (8, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    # ruler on the right: pivot to tip
    rx = t.shape[1] - 60
    py = 80 + int(round((PIV[1] - y0) * 4))
    ty = 80 + int(round((PIV[1] - tip_v - y0) * 4))
    cv2.line(t, (rx, py), (rx, ty), (120, 220, 255), 2)
    for yy in (py, ty):
        cv2.line(t, (rx - 10, yy), (rx + 10, yy), (120, 220, 255), 2)
    cv2.putText(t, f'{tip_v:.0f}px', (rx - 62, (py + ty) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 220, 255), 2, cv2.LINE_AA)
    # pivot marker line across
    cv2.line(t, (0, py), (rx - 12, py), (90, 90, 90), 1)
    return t

def pose_tile(img, label):
    t = V.wide(img)
    t = cv2.resize(t, (410, 395))
    t = cv2.copyMakeBorder(t, 80, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(t, label, (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 2, cv2.LINE_AA)
    return t

tiles = [
    tile(short_s, 'SHORTER hand = HOUR hand', 'moves with (h%12)*30 + m*0.5', 72.8),
    tile(long_s, 'LONGER hand = MINUTE hand', 'moves with m*6', 99.3),
    pose_tile(cv2.imread('recomposite_original.png'), 'original art pose (= 2:00)'),
    pose_tile(cv2.imread('preview_0900.png'), '9:00'),
    pose_tile(cv2.imread('preview_1200.png'), '12:00'),
]
H = max(t.shape[0] for t in tiles)
out = []
for t in tiles:
    if t.shape[0] < H:
        t = cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    out += [t, np.full((H, 8, 3), 30, np.uint8)]
cv2.imwrite('side_by_side_v8_hands.png', np.hstack(out))
print('side by side done')
