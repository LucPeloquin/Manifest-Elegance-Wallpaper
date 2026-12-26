import numpy as np, cv2
V='/workspace/manifest/v14'
glow=np.load(f'{V}/glow.npy').astype(np.float32)
gm=np.abs(glow).max(2)
p=cv2.imread('/workspace/manifest/v10/preview_0440.png')
pg=cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(np.float32)
H,W=pg.shape
yy,xx=np.mgrid[0:H,0:W]
src=np.stack([cv2.imread(f'{V}/seq/f{i:03d}.png') for i in range(240)])
gray=np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in src])
v10=p
f0=src[0]
d=np.abs(f0.astype(np.int16)-v10.astype(np.int16))
print('frame0 vs v10: identical', bool(np.array_equal(f0,v10)), 'max', int(d.max()), 'mean', float(d.mean()), 'changed px', int((d.max(2)>0).sum()))
cv2.imwrite(f'{V}/frame0_vs_v10_diff.png', np.clip(d.max(2)*20,0,255).astype(np.uint8))
side=np.hstack([f0, v10, np.repeat(np.clip(d.max(2)*20,0,255).astype(np.uint8)[:,:,None],3,2)])
cv2.imwrite(f'{V}/frame0_vs_v10.png', side)
f239=src[239]
print('frame239 vs v10 max', int(np.abs(f239.astype(np.int16)-v10.astype(np.int16)).max()))
print('frame120 vs v10 max', int(np.abs(src[120].astype(np.int16)-v10.astype(np.int16)).max()))

# tip positions: brightness-weighted centroid of the glow relative to local background, per frame
lum = gray  # luminance
def centroid(frame_lum, rows, x0=700, x1=1220):
    band=frame_lum[rows[0]:rows[1], x0:x1]
    # subtract row background estimated from sides
    bg=np.median(np.concatenate([frame_lum[rows[0]:rows[1], 560:680], frame_lum[rows[0]:rows[1], 1240:1360]],1),axis=1,keepdims=True)
    w=np.clip(band-bg-8,0,None)**2
    xs_=np.arange(x0,x1)[None,:]
    return float((w*xs_).sum()/w.sum())

tips={'top tip y0-12':(0,12),'top mid y60-80':(60,80),'top near attach y125-145':(125,145),
      'bot near attach y920-940':(920,940),'bot mid y990-1010':(990,1010),'bot tip y1068-1080':(1068,1080)}
series={k:np.array([centroid(gray[i],r) for i in range(240)]) for k,r in tips.items()}
base={k:v[0] for k,v in series.items()}
lines=['Tip x positions (brightness-weighted centroid, px). Offset is relative to frame 0.']
lines.append('frame  phase  ' + '  '.join(f'{k}' for k in tips))
for i in range(0,240,10):
    lines.append(f'{i:5d}  {np.sin(2*np.pi*i/240):+.3f}  ' + '  '.join(f'{series[k][i]:7.1f} ({series[k][i]-base[k]:+5.1f})' for k in tips))
for k in tips:
    o=series[k]-base[k]
    lines.append(f'{k}: center x0 {base[k]:.1f}, max right {o.max():+.1f} at f{int(o.argmax())}, max left {o.min():+.1f} at f{int(o.argmin())}, f120 {o[120]:+.1f}, f239 {o[239]:+.1f}')
# sign agreement
tt=series['top tip y0-12']-base['top tip y0-12']; bt=series['bot tip y1068-1080']-base['bot tip y1068-1080']
lines.append(f'top/bottom tip offset correlation {np.corrcoef(tt,bt)[0,1]:.4f}')
open(f'{V}/tip_positions.txt','w').write('\n'.join(lines)+'\n')
print('\n'.join(lines))
np.save(f'{V}/tip_series.npy', np.stack([series[k] for k in tips]))

# plot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(10,5))
t=np.arange(240)/30
for k in tips:
    ax.plot(t, series[k]-base[k], label=k)
for x,l in [(0,'center'),(2,'right extreme'),(4,'crossing'),(6,'left extreme'),(8,'center')]:
    ax.axvline(x,color='gray',ls=':',lw=0.8)
ax.axhline(0,color='k',lw=0.6)
ax.set_xlabel('time (s)'); ax.set_ylabel('x offset from approved pose (px)')
ax.set_title('v14 beam x offset over the loop'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f'{V}/tip_positions.png', dpi=110)
