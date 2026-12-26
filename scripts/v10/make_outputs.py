
import sys, os
sys.path.insert(0, '/workspace/manifest/v8')
os.chdir('/workspace/manifest/v8')
import numpy as np, cv2
import render_v8 as V8
import render_v4b as R

plate = cv2.imread('/workspace/manifest/v10/background_plate.png').astype(np.float32)
R.B = plate
h, m = V8.angles(4, 40)
p = V8.render(h, m)
cv2.imwrite('/workspace/manifest/v10/preview_0440.png', p)
print('preview', p.shape)

orig = cv2.imread('/workspace/manifest/v8/preview_0440.png')
# side by side, half size each so the sheet is manageable but still clear
a = cv2.resize(orig, (960, 540), interpolation=cv2.INTER_AREA)
b = cv2.resize(p, (960, 540), interpolation=cv2.INTER_AREA)
gap = np.full((540, 12, 3), 20, np.uint8)
sheet = np.hstack([a, gap, b])
# labels
cv2.putText(sheet, 'v8 original gold', (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
cv2.putText(sheet, 'v10 top and bottom beams', (960+12+16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
cv2.imwrite('/workspace/manifest/v10/comparison_gold_vs_corrected.png', sheet)

# crops of beams from the 4:40 still, enlarged
top = p[0:170, 800:1120]
bot = p[900:1080, 800:1120]
cv2.imwrite('/workspace/manifest/v10/crop_top_beam.png', cv2.resize(top, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC))
cv2.imwrite('/workspace/manifest/v10/crop_bottom_beam.png', cv2.resize(bot, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC))

# crops comparing original vs corrected
topc = np.hstack([orig[0:170, 800:1120], np.full((170,8,3),20,np.uint8), p[0:170, 800:1120]])
botc = np.hstack([orig[900:1080, 800:1120], np.full((180,8,3),20,np.uint8), p[900:1080, 800:1120]])
cv2.imwrite('/workspace/manifest/v10/crop_top_beam_vs_original.png', cv2.resize(topc, None, fx=2.2, fy=2.2, interpolation=cv2.INTER_CUBIC))
cv2.imwrite('/workspace/manifest/v10/crop_bottom_beam_vs_original.png', cv2.resize(botc, None, fx=2.2, fy=2.2, interpolation=cv2.INTER_CUBIC))
print('outputs written')
