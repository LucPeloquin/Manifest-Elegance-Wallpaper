import numpy as np, cv2
# Inner edge of the gold bezel, traced from the cleaned background.
POLY = np.array([
 [879,419],[1006,418],[1022,428],[1031,446],[1031,556],
 [1026,559],[1008,560],[1003,565],[996,572],[993,577],[992.5,620],[990,624],
 [920,624],[916,620],[916,577],[913,572],[906,565],[902,560],[880,559],[879,555],[878,430]
], np.int32)
def glass_alpha(H,W, poly=POLY, sigma=0.7):
    g=np.zeros((H,W),np.uint8); cv2.fillPoly(g,[poly.astype(np.int32)],1)
    return cv2.GaussianBlur(g.astype(np.float32),(0,0),sigma), g
