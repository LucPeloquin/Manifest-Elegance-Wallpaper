
import cv2, numpy as np, os
SRC = '/workspace/manifest/v8/background_plate.png'
OUT = '/workspace/manifest/v10'
os.makedirs(OUT + '/insp', exist_ok=True)
img = cv2.imread(SRC)
H, W = img.shape[:2]
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)

B, G, R = [img[:,:,i].astype(np.float32) for i in range(3)]
warm = R - B

# Wisp membership: background warmth is ~0-7; glow and beam are warmer.
w_warm = np.clip((warm - 6.0) / 16.0, 0, 1)

# Central column only: vertical beams live about x 810..1100 including glow.
col = np.clip((xs - 770) / 40.0, 0, 1) * np.clip((1150 - xs) / 40.0, 0, 1)

# Top bracelet end ~ y 150. Bottom bracelet end ~ y 916.
TOP_END = 150.0
BOT_END = 916.0
top_region = np.clip((TOP_END - ys) / 3.0, 0, 1)
bot_region = np.clip((ys - BOT_END) / 3.0, 0, 1)
region = np.maximum(top_region, bot_region)

w = w_warm * col * region
w = cv2.GaussianBlur(w, (0, 0), 0.8)
w = w * region

f_top = np.clip((TOP_END - ys) / TOP_END, 0, 1)
f_bot = np.clip((ys - BOT_END) / (H - 1 - BOT_END), 0, 1)
f = np.where(ys < 540, f_top, f_bot)

# Hold original gold until HOLD, then gold -> orange -> red -> magenta -> purple.
HOLD = 0.40

def target_hue(f):
    stops_f = np.array([0.00, HOLD, 0.52, 0.64, 0.76, 0.88, 1.00])
    stops_h = np.array([32.0, 32.0, 22.0, 6.0, 350.0, 334.0, 316.0])
    h = stops_h.copy()
    for i in range(1, len(h)):
        if h[i] > h[i-1]:
            h[i:] -= 360.0
    return np.interp(f, stops_f, h)

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
hue = hsv[:,:,0] * 2.0
target = target_hue(f)
delta = target - 32.0
delta = np.where(delta > 0, delta - 360.0, delta)
new_hue = (hue + delta * w) % 360.0
hsv[:,:,0] = new_hue / 2.0

shift_amt = np.clip(-delta / 70.0, 0, 1) * w
hsv[:,:,1] = np.clip(hsv[:,:,1] * (1.0 + 0.08 * shift_amt), 0, 255)

shifted = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
# Keep every pixel the recolor does not touch exactly as in v8, including HSV roundtrip.
alpha = np.clip(w * 4.0, 0, 1)  # tiny weights still blend; zero stays original
# Use the wisp weight itself so untouched pixels are exact.
alpha = (w > 0.002).astype(np.float32)
out = img.astype(np.float32) * (1 - alpha[:,:,None]) + shifted * alpha[:,:,None]
out = np.clip(out, 0, 255).astype(np.uint8)
# exact copy where alpha is 0
out[alpha == 0] = img[alpha == 0]
cv2.imwrite(OUT + '/background_plate.png', out)
cv2.imwrite(OUT + '/insp/weight.png', (w * 255).astype(np.uint8))
print('done')
