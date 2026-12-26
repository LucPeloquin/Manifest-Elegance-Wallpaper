
import cv2, numpy as np
fr=cv2.imread('/workspace/manifest/v13/seq/f150.png')
top=cv2.resize(fr[0:150,820:1100], None, fx=2.5, fy=2.5, interpolation=cv2.INTER_NEAREST)
bot=cv2.resize(fr[920:1080,820:1100], None, fx=2.5, fy=2.5, interpolation=cv2.INTER_NEAREST)
cv2.imwrite('/workspace/manifest/v13/clip_crop_150.png', np.vstack([top, bot]))
print('ok')
