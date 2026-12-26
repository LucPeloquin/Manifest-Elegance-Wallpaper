import cv2, numpy as np
f0=cv2.imread('seq/f000.png')
bg=cv2.imread('background_plate.png')
# extremes: top right around f40, top left around f80, bottom right f46, bottom left f80
pairs=[(40,'top'),(80,'top'),(46,'bot'),(80,'bot')]
rows=[]
for i,part in pairs:
    fi=cv2.imread(f'seq/f{i:03d}.png')
    if part=='top':
        sl=(slice(0,150), slice(720,1200))
    else:
        sl=(slice(915,1080), slice(720,1200))
    a=f0[sl]; b=fi[sl]; c=bg[sl]
    d=np.abs(b.astype(np.int16)-a.astype(np.int16)).mean(2)
    amp=cv2.cvtColor(np.clip(d*5,0,255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    row=np.hstack([a,b,c,amp])
    cv2.putText(row, f'{part} f0 | f{i} | plate | |f{i}-f0|x5', (8,18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
    rows.append(row)
cv2.imwrite('background_crops_extremes.png', np.vstack(rows))
print('wrote')
