
import numpy as np, cv2
p=cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
glow=np.load('/workspace/manifest/v13/glow.npy').astype(np.float32)
static=np.load('/workspace/manifest/v13/static.npy').astype(np.float32)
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
d0=raw(0.0)
i=150
dx=raw(2*np.pi*i/240)-d0
moved=cv2.remap(glow,(xs-dx).astype(np.float32),ys,interpolation=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
out=static+moved
lo=(out< -0.5).any(2)
hi=(out>255.5).any(2)
vis=np.clip(out,0,255).astype(np.uint8)
vis[lo]=(0,0,255)
vis[hi]=(0,255,0)
cv2.imwrite('/workspace/manifest/v13/clip_map_150.png', np.vstack([vis[0:160,740:1160], vis[910:1080,740:1160]]))
print('lo', int(lo.sum()), 'hi', int(hi.sum()))
# how negative
print('lo min', float(out.min()), 'hi max', float(out.max()))
# compare linear interpolation clipping
moved_l=cv2.remap(glow,(xs-dx).astype(np.float32),ys,interpolation=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
outl=static+moved_l
print('linear lo', int((outl< -0.5).sum()), 'hi', int((outl>255.5).sum()), 'min', float(outl.min()), 'max', float(outl.max()))
