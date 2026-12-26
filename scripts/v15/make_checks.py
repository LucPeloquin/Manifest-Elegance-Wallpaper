import cv2, numpy as np
P=np.load('flame_premult.npy')
a=np.load('flame_alpha.npy')
bg=np.load('background_plate.npy')
# flame layer preview: premultiplied contribution on black, plus alpha
vis=np.clip(P,0,255).astype(np.uint8)
cv2.imwrite('flame_layer_separated.png', vis)
cv2.imwrite('flame_layer.png', vis)
cv2.imwrite('background_plate_separated.png', np.clip(np.rint(bg),0,255).astype(np.uint8))
cv2.imwrite('background_plate.png', np.clip(np.rint(bg),0,255).astype(np.uint8))
cv2.imwrite('flame_alpha.png', np.clip(a*255,0,255).astype(np.uint8))

f0=cv2.imread('seq/f000.png')
v=cv2.imread('/workspace/manifest/v10/preview_0440.png')
d=np.abs(f0.astype(np.int16)-v.astype(np.int16)).mean(2)
amp=np.clip(d*6,0,255).astype(np.uint8)
amp=cv2.cvtColor(amp, cv2.COLOR_GRAY2BGR)
sheet=np.hstack([v, f0, amp])
cv2.imwrite('frame0_vs_v10.png', sheet)
# crops of flame
cv2.imwrite('frame0_vs_v10_top.png', np.hstack([v[0:160,720:1200], f0[0:160,720:1200], amp[0:160,720:1200]]))
cv2.imwrite('frame0_vs_v10_bot.png', np.hstack([v[910:1080,720:1200], f0[910:1080,720:1200], amp[910:1080,720:1200]]))

idxs=[0,20,36,56,80,104,124,148,168,190,216,239]
tiles=[]
for i in idxs:
    fr=cv2.imread(f'seq/f{i:03d}.png')
    top=fr[0:150,740:1180]
    bot=fr[915:1080,740:1180]
    tile=np.vstack([top, bot])
    cv2.putText(tile, f'f{i}', (8,22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)
    tiles.append(tile)
rows=[]
for r in range(0,12,4):
    rows.append(np.hstack(tiles[r:r+4]))
cv2.imwrite('contact_sheet.png', np.vstack(rows))

# background crops extremes vs frame 0
# find extremes by displacement sign: frames 36 right? check tip
def tipx(fr, y0,y1):
    g=fr[y0:y1,740:1180].astype(np.float32)
    lum=g.max(2)
    # weight bright
    w=np.clip(lum-40,0,None)
    xs=np.arange(740,1180)
    if w.sum()<1: return None
    return float((w.sum(0)*xs).sum()/w.sum())
for i in range(0,240,2):
    fr=cv2.imread(f'seq/f{i:03d}.png')
    print(i, 'top', None if tipx(fr,4,40) is None else round(tipx(fr,4,40),1), 'bot', round(tipx(fr,1040,1076),1))
