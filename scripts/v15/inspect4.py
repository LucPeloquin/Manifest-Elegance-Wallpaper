
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png')
def crop(img,y0,y1,x0,x1,s=2):
    return cv2.resize(img[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=cv2.INTER_NEAREST)
cv2.imwrite('/workspace/manifest/v15/i_attach_top.png', crop(p,110,230,760,1160,2))
cv2.imwrite('/workspace/manifest/v15/i_attach_bot.png', crop(p,840,960,760,1160,2))
# background sides
cv2.imwrite('/workspace/manifest/v15/i_side_top.png', crop(p,0,200,560,1360,1))
cv2.imwrite('/workspace/manifest/v15/i_side_bot.png', crop(p,880,1080,560,1360,1))
gray=p.mean(2)
# find bracelet rows by looking at bright gold
for y in range(130,200,2):
    print('top',y, round(float(gray[y,900:1020].mean()),1), round(float(gray[y,820:860].mean()),1), round(float(gray[y,1060:1100].mean()),1))
for y in range(860,940,2):
    print('bot',y, round(float(gray[y,900:1020].mean()),1), round(float(gray[y,820:860].mean()),1), round(float(gray[y,1060:1100].mean()),1))
