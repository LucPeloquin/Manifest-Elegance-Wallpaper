
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
g = np.load('/workspace/manifest/v12/glow_hp.npy')
st = p - g
H,W = p.shape[:2]
# crops: top flame region and sides
def save(name, img, scale=2):
    img = np.clip(img,0,255).astype(np.uint8)
    cv2.imwrite(f'/workspace/manifest/v15/{name}.png', cv2.resize(img,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST))
# regions
top = (slice(0,170), slice(680,1240))
bot = (slice(890,1080), slice(680,1240))
save('i_src_top', p[top])
save('i_static_top', st[top])
save('i_static_bot', st[bot])
save('i_glow_top', g[top]+0)
save('i_glow_signed_top', g[top]*2+128)
save('i_glow_signed_bot', g[bot]*2+128)
# grain stats in dark areas
gray = cv2.cvtColor(p.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
for name,(y0,y1,x0,x1) in {'topL':(0,140,690,760),'topR':(20,140,1140,1210),'botL':(940,1080,690,760),'botR':(940,1080,1140,1210),'far':(300,500,100,300)}.items():
    a = gray[y0:y1,x0:x1]
    hp = a - cv2.GaussianBlur(a,(0,0),2)
    print(name, 'mean', round(float(a.mean()),2), 'std', round(float(a.std()),2), 'hp std', round(float(hp.std()),2), 'color mean', np.round(p[y0:y1,x0:x1].mean((0,1)),1))
# horizontal profile of luminance at several rows
for y in [5,40,80,120,150,930,980,1030,1075]:
    row = gray[y]
    prof = [round(float(row[x:x+10].mean()),1) for x in range(680,1240,20)]
    print('y',y, prof)
