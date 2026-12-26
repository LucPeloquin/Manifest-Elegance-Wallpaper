
import numpy as np, cv2
p=cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
glow=np.load('/workspace/manifest/v13/glow.npy').astype(np.float32)
static=np.load('/workspace/manifest/v13/static.npy').astype(np.float32)
print('static min', static.min(), 'glow min', glow.min(), 'p min', p.min())
print('static <0 count', int((static< -0.5).sum()), 'static>255', int((static>255.5).sum()))

# compare unclipped reconstruction at a moved frame
H,W=p.shape[:2]
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
TOP_ATTACH=148.0; BOT_ATTACH=916.0
d_top=np.clip((TOP_ATTACH-ys)/TOP_ATTACH,0,1)
d_bot=np.clip((ys-BOT_ATTACH)/(H-1-BOT_ATTACH),0,1)
d=np.where(ys<540,d_top,d_bot).astype(np.float32)
env=d*d*(3-2*d)
col=np.clip((xs-700)/30,0,1)*np.clip((1220-xs)/30,0,1)
vert=((ys<TOP_ATTACH)|(ys>BOT_ATTACH)).astype(np.float32)
env=(env*col*vert).astype(np.float32)
AMP=44.0
def raw(phase):
    top=0.85*np.sin(2*np.pi*0.55*d - phase)+0.25*np.sin(phase + 0.4)
    bot=0.85*np.sin(2*np.pi*0.55*d - phase + 1.7)+0.25*np.sin(phase + 1.9)
    return (env*np.where(ys<540,top,bot)*AMP).astype(np.float32)
d0=raw(0)
for i in [0,60,120,180]:
    dx=raw(2*np.pi*i/240)-d0
    moved=cv2.remap(glow,(xs-dx).astype(np.float32),ys,interpolation=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    out=static+moved
    lo=out< -0.5; hi=out>255.5
    print('frame', i, 'lo', int(lo.sum()), 'hi', int(hi.sum()), 'min', float(out.min()), 'max', float(out.max()))
    if lo.any():
        yy,xx=np.where(lo)
        print('  lo bbox', yy.min(), yy.max(), xx.min(), xx.max(), 'outside beams', int((~(((yy<160)&(xx>740)&(xx<1180))|((yy>900)&(xx>740)&(xx<1180)))).sum()))
    if hi.any():
        yy,xx=np.where(hi)
        print('  hi bbox', yy.min(), yy.max(), xx.min(), xx.max())

# saved frame vs v10 outside beams
f60=cv2.imread('/workspace/manifest/v13/seq/f060.png').astype(np.int16)
v10=cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.int16)
diff=np.abs(f60-v10).max(2)
mask=np.ones((H,W), bool)
mask[0:160,730:1190]=False
mask[900:1080,730:1190]=False
print('f60 outside beam boxes max diff', int(diff[mask].max()), 'count changed', int((diff[mask]>0).sum()))
