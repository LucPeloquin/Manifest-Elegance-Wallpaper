
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png')
names=['background_plate','background_plate_clean','bg_clean2','bg_telea_full','fill_dir_full','fill_dir2_full','fill_smooth_full']
ims=[]
for n in names:
    a=cv2.imread(f'/workspace/manifest/{n}.png')
    print(n, None if a is None else a.shape)
    if a is None: continue
    top=a[0:200,620:1300]
    bot=a[880:1080,620:1300]
    t=np.vstack([top,bot])
    cv2.putText(t,n,(10,20),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1)
    ims.append(t)
cv2.imwrite('/workspace/manifest/v15/i_plates.png', np.hstack(ims))
