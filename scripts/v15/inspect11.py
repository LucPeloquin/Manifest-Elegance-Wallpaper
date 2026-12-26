
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
g=p.mean(2)
hp=g-cv2.GaussianBlur(g,(0,0),1.5)
regions={
 'bot shadow L':(920,960,850,900),
 'bot shadow R':(920,960,1060,1110),
 'bot side L':(920,1000,700,780),
 'bot side R':(920,1000,1140,1220),
 'bot lower L':(1000,1070,700,800),
 'top side L':(10,140,660,750),
 'top side R':(10,140,1160,1240),
}
for k,(y0,y1,x0,x1) in regions.items():
    print(k,'mean',round(float(g[y0:y1,x0:x1].mean()),1),'hpstd',round(float(hp[y0:y1,x0:x1].std()),2))
