import cv2, numpy as np
p = cv2.imread('/workspace/manifest/v10/preview_0440.png').astype(np.float32)
plate = cv2.imread('/workspace/manifest/v10/background_plate.png').astype(np.float32)
glow = np.load('glow.npy')
beam8 = np.load('beam_nlm_8.npy')
H,W = p.shape[:2]
ys, xs = np.mgrid[0:H,0:W].astype(np.float32)

TOP_END = 150.0
BOT_END = 916.0

def envelope():
    # 0 at bracelet, grows toward far end
    d_top = np.clip((TOP_END - ys) / TOP_END, 0, 1)
    d_bot = np.clip((ys - BOT_END) / (H-1 - BOT_END), 0, 1)
    d = np.where(ys < 540, d_top, d_bot)
    # smooth start
    env = d*d*(3-2*d)
    env = env ** 0.85
    # only central column, fade outside
    col = np.clip((xs-740)/30,0,1)*np.clip((1180-xs)/30,0,1)
    vert = ((ys < TOP_END+2) | (ys > BOT_END-2)).astype(np.float32)
    return env*col*vert, d

def disp(phase, amp=11.0):
    env, d = envelope()
    # traveling wave along the beam, plus a slower sway. phase periodic.
    wave = (
        0.72*np.sin(2*np.pi*1.15*d - phase) +
        0.38*np.sin(2*np.pi*2.05*d + phase + 1.3) +
        0.22*np.sin(phase + 0.4)
    )
    # top and bottom slightly different phase so they don't mirror lockstep
    wave_b = (
        0.72*np.sin(2*np.pi*1.15*d - phase + 2.1) +
        0.38*np.sin(2*np.pi*2.05*d + phase + 0.2) +
        0.22*np.sin(phase + 1.7)
    )
    w = np.where(ys < 540, wave, wave_b)
    dx = env * amp * w
    # tiny vertical undulation, small so color bands barely shift
    dy = env * 1.6 * np.sin(2*np.pi*1.4*d + phase + 0.7)
    return dx.astype(np.float32), dy.astype(np.float32)

def warp_layer(layer, dx, dy):
    map_x = (xs - dx).astype(np.float32)
    map_y = (ys - dy).astype(np.float32)
    return cv2.remap(layer, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

def frame(layer, phase, amp=11.0):
    dx, dy = disp(phase, amp)
    moved = warp_layer(layer, dx, dy)
    out = p - layer + moved
    return out, dx

# restrict layers to central beams
def restrict(layer):
    m = np.zeros((H,W), np.float32)
    m[0:152, 750:1170] = 1
    m[914:H, 750:1170] = 1
    m = cv2.GaussianBlur(m, (0,0), 2)
    m[152:914] = 0
    return layer * m[:,:,None]

raw = restrict(glow)
b8 = restrict(beam8)

for name, layer in [('raw', raw), ('nlm8', b8)]:
    for i, ph in enumerate([0.0, 1.6, 3.2, 4.7]):
        out, dx = frame(layer, ph, 12)
        out8 = np.clip(out, 0, 255).astype(np.uint8)
        if ph == 0:
            print(name, 'phase0 diff', np.abs(out-p).max())
        top = out8[0:160, 740:1180]
        bot = out8[905:1080, 740:1180]
        cv2.imwrite(f'insp_{name}_{i}_top.png', cv2.resize(top,None,fx=1.7,fy=1.7,interpolation=cv2.INTER_CUBIC))
        cv2.imwrite(f'insp_{name}_{i}_bot.png', cv2.resize(bot,None,fx=1.7,fy=1.7,interpolation=cv2.INTER_CUBIC))
        print(name, i, 'clip low', int((out< -0.5).sum()), 'clip high', int((out>255.5).sum()), 'maxdx', float(np.abs(dx).max()))
