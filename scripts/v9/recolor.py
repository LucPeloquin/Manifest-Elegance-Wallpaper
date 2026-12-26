import cv2, numpy as np, os
SRC = '/workspace/manifest/v8/background_plate.png'
img = cv2.imread(SRC).astype(np.float32)
H, W = img.shape[:2]
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)

# Watch + bracelet protection. Bracelet spans about x 838..1070, y 148..918.
# Case spans about x 640..1270, y 290..800, plus thin gold frame out to ~x 600/1320, y 200..890.
protect = np.zeros((H, W), np.float32)
cv2.rectangle(protect, (826, 146), (1082, 920), 1, -1)
# octagonal case + frame: polygon
case = np.array([[640,300],[700,292],[1210,292],[1272,300],[1280,360],[1280,720],[1270,790],[1210,806],[700,806],[640,790],[628,720],[628,360]], np.int32)
cv2.fillPoly(protect, [case], 1)
# outer thin frame
frame = np.array([[600,250],[660,205],[1250,205],[1315,250],[1330,330],[1330,760],[1315,840],[1250,885],[660,885],[600,840],[585,760],[585,330]], np.int32)
cv2.fillPoly(protect, [frame], 1)
protect = cv2.GaussianBlur(protect, (0, 0), 2.0)

B, G, R = img[:,:,0], img[:,:,1], img[:,:,2]
warm = R - B
sat = (img.max(2) - img.min(2)) / np.maximum(img.max(2), 1)
# wisp weight: warm and saturated, outside protection
w = np.clip((warm - 10.0) / 28.0, 0, 1) * np.clip((sat - 0.18) / 0.25, 0, 1)
w = w * (1 - protect)
w = cv2.GaussianBlur(w, (0, 0), 1.2)

# progress t: 0 gold near the watch, 1 purple far away.
# Vertical beams: distance beyond bracelet ends.
t_top = np.clip((146 - ys) / 146.0, 0, 1)
t_bot = np.clip((ys - 918) / (H - 1 - 918), 0, 1)
# Side beams: horizontal distance from case sides.
t_left = np.clip((600 - xs) / 600.0, 0, 1)
t_right = np.clip((xs - 1320) / (W - 1 - 1320), 0, 1)

# Blend regions by position.
# Use vertical progress inside the central column, side progress outside.
col = np.clip((xs - 780) / 60.0, 0, 1) * np.clip((1130 - xs) / 60.0, 0, 1)
vert = np.where(ys < 540, t_top, t_bot)
side = np.where(xs < 960, t_left, t_right)
# central column only matters above/below bracelet; beside bracelet col is protected anyway
t = col * vert + (1 - col) * side
# For diagonal beams, side progress is horizontal distance, which increases outward. Good.

def hue_target(t):
    # degrees. gold 32 -> orange 24 -> red 4 -> crimson 350 -> magenta 338 -> purple 318
    stops_t = np.array([0.00, 0.22, 0.42, 0.60, 0.78, 1.00])
    stops_h = np.array([32.0, 26.0, 8.0, 352.0, 338.0, 318.0])
    # unwrap
    h = stops_h.copy()
    for i in range(1, len(h)):
        if h[i] > h[i-1]:
            h[i:] -= 360
    return np.interp(t, stops_t, h)

hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
hue = hsv[:,:,0] * 2.0  # degrees
# original hue near 32; shift by delta toward target, scaled by wisp weight
target = hue_target(t)
# delta going downward
delta = target - 32.0
delta = np.where(delta > 0, delta - 360, delta)
new_hue = (hue + delta * w) % 360.0
hsv[:,:,0] = new_hue / 2.0
out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
cv2.imwrite('/workspace/manifest/v9/background_plate.png', out)
cv2.imwrite('/workspace/manifest/v9/insp/wisp_weight.png', (w * 255).astype(np.uint8))
cv2.imwrite('/workspace/manifest/v9/insp/t_field.png', (np.clip(t,0,1) * 255).astype(np.uint8))
print('saved', w.mean(), protect.mean())
