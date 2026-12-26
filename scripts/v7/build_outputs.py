import numpy as np, cv2, os
import render_v7 as V
import render_v4b as R
import sys
sys.path.insert(0, '../v6')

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
