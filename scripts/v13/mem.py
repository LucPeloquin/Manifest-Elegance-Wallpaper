
import numpy as np, resource
def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
H,W=1080,1920
ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
print('grid', rss(), ys.dtype)
d=ys/100
print('d', rss())
z=np.sin(2*np.pi*1.05*d - 0.0)
print('sin', rss(), z.dtype, z.shape)
