import numpy as np, cv2, datetime, os
W='/workspace/manifest/v16/wallpaper'
plate=cv2.imread(f'{W}/background_plate.png')
def composite(h,m):
    i=(h%12)*60+m
    fr=cv2.imread(f'{W}/frames/m_{i:03d}.png')
    out=plate.copy(); out[400:650,840:1070]=fr
    return out
now=datetime.datetime.now()
H,M=now.hour,now.minute
label=f'{H:02d}{M:02d}'
cur=composite(H,M)
fn=f'/workspace/manifest/v16/current_time_{label}.png'
cv2.imwrite(fn,cur)
print('current', now.strftime('%H:%M:%S'), fn, 'index', (H%12)*60+M, 'angles', (H%12)*30+M*0.5, M*6)
cv2.imwrite(f'{W}/preview.jpg', cv2.resize(cur,(512,288),interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY,90])

times=[(12,0),(1,5),(2,10),(3,0),(4,40),(6,0),(6,30),(7,35),(9,0),(10,10),(12,10),(H,M)]
tiles=[]
for k,(h,m) in enumerate(times):
    img=composite(h,m)
    crop=img[380:680,800:1110]
    t=cv2.resize(crop,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC)
    t=cv2.copyMakeBorder(t,56,0,0,0,cv2.BORDER_CONSTANT,value=(24,24,24))
    ha=(h%12)*30+m*0.5; ma=m*6
    lab=f'{h:02d}:{m:02d}' + ('  (now)' if k==len(times)-1 else '')
    cv2.putText(t, lab, (10,26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240,240,240), 2, cv2.LINE_AA)
    cv2.putText(t, f'hour {ha:g} deg  min {ma:g} deg', (10,48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190,190,190), 1, cv2.LINE_AA)
    tiles.append(t)
cols=4
rows=[]
for r in range(0,len(tiles),cols):
    row=tiles[r:r+cols]
    while len(row)<cols: row.append(np.full_like(tiles[0],24))
    rows.append(np.hstack([np.hstack([x,np.full((x.shape[0],6,3),24,np.uint8)]) for x in row]))
sheet=np.vstack([np.vstack([r,np.full((6,r.shape[1],3),24,np.uint8)]) for r in rows])
cv2.imwrite('/workspace/manifest/v16/contact_sheet.png', sheet)
print('sheet', sheet.shape)
