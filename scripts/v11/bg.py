import cv2, numpy as np
p = cv2.imread('/workspace/manifest/v10/background_plate.png').astype(np.float32)
H,W = p.shape[:2]
bg = p.copy()
# horizontal interpolation across the beam column, per row, using anchors outside glow
def fill(y0,y1,xl,xr):
    for y in range(y0,y1):
        # anchor: median of a small window to reduce noise? keep texture: use single column average of 3
        L = p[y, xl-6:xl].mean(0)
        Rr = p[y, xr:xr+6].mean(0)
        t = np.linspace(0,1,xr-xl)[:,None]
        bg[y, xl:xr] = L*(1-t) + Rr*t
fill(0,152,770,1130)
fill(914,H,770,1130)
cv2.imwrite('bg_hinterp.png', np.clip(bg,0,255).astype(np.uint8))
glow = p - bg
cv2.imwrite('glow_hinterp.png', np.clip(glow*2+20,0,255).astype(np.uint8))
np.save('bg_hinterp.npy', bg)
# crops
cv2.imwrite('insp_bg_top.png', cv2.resize(bg[0:160,740:1180],None,fx=2,fy=2))
cv2.imwrite('insp_bg_bot.png', cv2.resize(bg[905:1080,740:1180],None,fx=2,fy=2))
