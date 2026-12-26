import cv2, numpy as np
p = cv2.imread('/workspace/manifest/v10/background_plate.png').astype(np.float32)
H,W = p.shape[:2]

# Low-frequency background: blur, then horizontally interpolate the blurred image across the beam.
low = cv2.GaussianBlur(p, (0,0), 6.0)
bg_low = low.copy()
def fill_low(y0,y1,xl,xr):
    for y in range(y0,y1):
        L = low[y, xl-4:xl].mean(0)
        Rr = low[y, xr:xr+4].mean(0)
        t = np.linspace(0,1,xr-xl)[:,None]
        bg_low[y, xl:xr] = L*(1-t) + Rr*t
fill_low(0,153,760,1140)
fill_low(912,H,760,1140)

# Grain: high-pass of source. Inside the beam, borrow grain by shifting from the side.
hp = p - cv2.GaussianBlur(p, (0,0), 2.2)
grain = hp.copy()
# shift amounts chosen so source columns are outside the glow
SHIFT = 380
for y0,y1 in [(0,153),(912,H)]:
    # left half from further left, right half from further right
    mid = 955
    grain[y0:y1, 760:mid] = hp[y0:y1, 760-SHIFT:mid-SHIFT]
    grain[y0:y1, mid:1140] = hp[y0:y1, mid+SHIFT:1140+SHIFT]

bg = bg_low + grain
# outside the filled columns, bg must equal p exactly so glow is zero there
mask = np.zeros((H,W), np.float32)
mask[0:153, 760:1140] = 1
mask[912:H, 760:1140] = 1
# feather mask edges so transition is smooth, but keep outside exact
mask = cv2.GaussianBlur(mask, (0,0), 3)
mask[:, :760] = 0
mask[:, 1140:] = 0
mask[153:912, :] = 0
bg = p*(1-mask[:,:,None]) + bg*mask[:,:,None]

glow = p - bg
np.save('bg.npy', bg)
np.save('glow.npy', glow)
cv2.imwrite('bg.png', np.clip(bg,0,255).astype(np.uint8))
cv2.imwrite('insp_bg2_top.png', cv2.resize(np.clip(bg[0:165,700:1220],0,255).astype(np.uint8),None,fx=1.8,fy=1.8,interpolation=cv2.INTER_NEAREST))
cv2.imwrite('insp_bg2_bot.png', cv2.resize(np.clip(bg[900:1080,700:1220],0,255).astype(np.uint8),None,fx=1.8,fy=1.8,interpolation=cv2.INTER_NEAREST))
gv = np.clip(glow*1.6 + 30, 0, 255).astype(np.uint8)
cv2.imwrite('insp_glow2.png', cv2.resize(gv, (960,540)))
print('glow min/max', glow.min(), glow.max())
print('recon', np.abs((bg+glow)-p).max())
