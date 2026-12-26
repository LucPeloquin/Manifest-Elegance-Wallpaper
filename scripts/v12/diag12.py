import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
static = np.load('/workspace/manifest/v12/static.npy')
glow = np.load('/workspace/manifest/v12/glow.npy')

def hp(a):
    return a - cv2.GaussianBlur(a, (0,0), 1.3)

def corr(u, v):
    u = u.ravel()-u.mean(); v=v.ravel()-v.mean()
    den = np.sqrt((u*u).sum()*(v*v).sum())
    return float((u*v).sum()/den) if den else 0.0

regions = {
 'side': (slice(10,140), slice(560,720)),
 'top halo L': (slice(10,140), slice(800,870)),
 'top core': (slice(50,140), slice(920,990)),
 'top filament zone': (slice(40,140), slice(985,1010)),
 'bot core': (slice(980,1070), slice(930,1000)),
 'bot near bracelet': (slice(925,960), slice(840,900)),
}
for name, sl in regions.items():
    print(name,
          'p hp', round(float(hp(p)[sl].std()),2),
          'static hp', round(float(hp(static)[sl].std()),2),
          'glow hp', round(float(hp(glow)[sl].std()),2),
          'corr static/p', round(corr(hp(static)[sl], hp(p)[sl]),3),
          'corr glow/p', round(corr(hp(glow)[sl], hp(p)[sl]),3))
