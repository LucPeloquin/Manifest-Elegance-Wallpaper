
import cv2, numpy as np
v10=cv2.imread('/workspace/manifest/v10/background_plate.png')
v8=cv2.imread('/workspace/manifest/v8/background_plate.png')
cv2.imwrite('/workspace/manifest/v10/insp/top_zoom.png', cv2.resize(v10[0:160,830:1080],None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST))
cv2.imwrite('/workspace/manifest/v10/insp/bot_zoom.png', cv2.resize(v10[910:1080,830:1080],None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST))
