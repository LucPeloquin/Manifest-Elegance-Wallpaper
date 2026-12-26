import cv2, numpy as np

img = cv2.imread('/workspace/manifest/v8/background_plate.png').astype(np.float32)
w = np.load('wisp_weight.npy')
protect = np.load('protect.npy')
t = np.load('t_field.npy')
H, W = w.shape
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)

# Where the image is allowed to move: wisp neighborhood, fading to zero on the watch.
infl = cv2.dilate((w > 0.05).astype(np.uint8), np.ones((31, 31), np.uint8)).astype(np.float32)
infl = cv2.GaussianBlur(infl, (0, 0), 14)
infl = np.clip(infl, 0, 1) * (1 - protect)
# keep thin gold frame and watch fixed
infl = cv2.GaussianBlur(infl, (0, 0), 3)

def displacement(phase):
    # Slow traveling waves. Vertical beams sway sideways; side beams sway vertically.
    # Two frequencies so the motion is not a rigid slide.
    sway_x = (
        15.0 * np.sin(2 * np.pi * ys / 210.0 + phase)
        + 7.0 * np.sin(2 * np.pi * ys / 95.0 - 2.0 * phase + 0.8)
    )
    sway_y = (
        12.0 * np.sin(2 * np.pi * xs / 240.0 + phase + 1.1)
        + 5.0 * np.sin(2 * np.pi * xs / 110.0 - 1.0 * phase)
    )
    # along-beam drift, smaller, so the light also breathes along its length
    drift_y = 4.0 * np.sin(2 * np.pi * ys / 260.0 + phase * 1.0 + 0.4)
    drift_x = 3.0 * np.sin(2 * np.pi * xs / 300.0 - phase * 1.0)

    col = np.clip((xs - 760) / 70.0, 0, 1) * np.clip((1150 - xs) / 70.0, 0, 1)
    # taper motion near the watch so beams stay attached
    # vertical: distance from bracelet ends
    near_top = np.clip((146 - ys) / 70.0, 0, 1)
    near_bot = np.clip((ys - 918) / 70.0, 0, 1)
    vert_env = np.where(ys < 540, near_top, near_bot)
    side_env = np.clip(np.minimum(np.abs(xs - 620), np.abs(xs - 1300)) / 90.0, 0, 1)
    # side beams are away from center
    env_v = col * vert_env
    env_s = (1 - col) * np.clip((np.abs(xs - 955) - 280) / 120.0, 0, 1)

    dx = infl * (env_v * sway_x + env_s * drift_x)
    dy = infl * (env_s * sway_y + env_v * drift_y)
    return dx.astype(np.float32), dy.astype(np.float32)

def warp(phase):
    dx, dy = displacement(phase)
    map_x = (xs - dx).astype(np.float32)
    map_y = (ys - dy).astype(np.float32)
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def recolor(frame):
    B, G, R = frame[:,:,0], frame[:,:,1], frame[:,:,2]
    warm = R - B
    sat = (frame.max(2) - frame.min(2)) / np.maximum(frame.max(2), 1)
    ww = np.clip((warm - 10.0) / 28.0, 0, 1) * np.clip((sat - 0.18) / 0.25, 0, 1)
    ww = ww * (1 - protect)
    # drop small gold decorations, same rule as the still
    binary = (ww > 0.12).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(binary, 8)
    keep = np.zeros((H, W), np.uint8)
    for i in range(1, n):
        if st[i, 4] >= 2500:
            keep[lab == i] = 1
    keep = cv2.dilate(keep, np.ones((9, 9), np.uint8)).astype(np.float32)
    keep = cv2.GaussianBlur(keep, (0, 0), 2.0)
    ww = cv2.GaussianBlur(ww * keep, (0, 0), 1.2)

    stops_t = np.array([0.00, 0.20, 0.40, 0.58, 0.76, 1.00])
    stops_h = np.array([32.0, 24.0, 6.0, 350.0, 334.0, 312.0])
    h = stops_h.copy()
    for i in range(1, len(h)):
        if h[i] > h[i-1]:
            h[i:] -= 360
    target = np.interp(t, stops_t, h)
    delta = target - 32.0
    delta = np.where(delta > 0, delta - 360, delta)
    hsv = cv2.cvtColor(np.clip(frame, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hue = hsv[:,:,0] * 2.0
    hsv[:,:,0] = ((hue + delta * ww) % 360.0) / 2.0
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

if __name__ == '__main__':
    base = recolor(img)
    still = cv2.imread('background_plate.png')
    print('phase0 vs still', np.abs(base.astype(int) - still.astype(int)).mean())
    for i, ph in enumerate([0, 1.2, 2.4, 3.6, 4.8]):
        fr = recolor(warp(ph))
        cv2.imwrite(f'insp/anim_test_{i}.png', fr)
        dx, dy = displacement(ph)
        print(i, 'max disp', float(np.abs(dx).max()), float(np.abs(dy).max()))
