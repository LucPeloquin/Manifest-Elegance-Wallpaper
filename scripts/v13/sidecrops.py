
import numpy as np, cv2
frames=[0,40,80,120,148,180,220]
def crop(img,y0,y1,x0,x1):
    return cv2.resize(img[y0:y1,x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
rows_top=[]
rows_bot=[]
for i in frames:
    im=cv2.imread(f'/workspace/manifest/v12/seq/f{i:03d}.png')
    # left and right of top beam
    t=np.hstack([crop(im,0,150,680,860), crop(im,0,150,1040,1220)])
    b=np.hstack([crop(im,920,1080,680,860), crop(im,920,1080,1040,1220)])
    cv2.putText(t, str(i), (8,24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 1)
    rows_top.append(t)
    rows_bot.append(b)
cv2.imwrite('/workspace/manifest/v13/v12_sides_top.png', np.vstack(rows_top))
cv2.imwrite('/workspace/manifest/v13/v12_sides_bot.png', np.vstack(rows_bot))
print('ok')
