import numpy as np, cv2, os, sys
import render_v4b as R

# v7: both hands drawn from the same geometric outline style as v6's moved
# hour hand / restyled minute hand, but with a darker metallic stroke.
# Hour hand keeps v6 geometry: outer v 17.0..99.3
# Minute hand keeps v6 geometry: outer v 17.0..72.8

def geom(v0, v1):
    u, v = R.local(0.0)
    sd_o = R.sd_rr(u, v, -0.9, 17.3, v0, v1, 8.0)
    sd_i = R.sd_rr(u, v, -0.6, 9.0, v0 + 8.5, v1 - 8.3, 5.0)
    a = (np.clip(0.5 - sd_o / 1.3, 0, 1) * np.clip(0.5 + sd_i / 1.3, 0, 1)).astype(np.float32)
    return sd_o, sd_i, a

# Metallic cross-section across the stroke, t = distance inward from outer edge.
# BGR. Dark shaded outer rim -> dark body -> bright specular ridge -> mid body
# -> shaded inner edge.
PROF_D = np.array([-0.6, 0.0, 0.8, 1.8, 2.8, 3.6, 4.4, 5.4, 6.6, 7.6, 8.5], np.float32)
PROFILES = {
  'A': np.array([
     [34, 26, 30],
     [40, 30, 36],
     [58, 44, 52],
     [92, 74, 84],
     [150, 132, 142],
     [205, 192, 200],
     [150, 130, 142],
     [96, 76, 88],
     [70, 54, 64],
     [52, 38, 46],
     [38, 28, 34]], np.float32),
  'B': np.array([
     [26, 20, 24],
     [32, 24, 30],
     [50, 38, 46],
     [84, 66, 76],
     [140, 120, 132],
     [196, 182, 192],
     [136, 116, 128],
     [84, 64, 76],
     [60, 44, 54],
     [42, 30, 38],
     [30, 22, 28]], np.float32),
  'C': np.array([
     [44, 34, 40],
     [52, 40, 48],
     [72, 56, 66],
     [104, 86, 96],
     [158, 140, 150],
     [214, 202, 210],
     [160, 140, 152],
     [108, 86, 98],
     [82, 64, 74],
     [62, 46, 56],
     [46, 34, 42]], np.float32),

  'D': np.array([
     [18, 14, 16],
     [22, 16, 20],
     [40, 30, 36],
     [70, 56, 64],
     [140, 126, 134],
     [232, 226, 230],
     [150, 134, 144],
     [78, 60, 70],
     [52, 38, 46],
     [34, 24, 30],
     [20, 14, 18]], np.float32),
  'E': np.array([
     [22, 17, 20],
     [28, 21, 25],
     [46, 35, 41],
     [78, 62, 70],
     [150, 136, 144],
     [225, 218, 222],
     [160, 144, 154],
     [88, 70, 80],
     [60, 45, 54],
     [40, 29, 36],
     [26, 19, 23]], np.float32),
}

def metal_col(sd_o, prof):
    t = -sd_o
    col = np.zeros_like(R.M)
    for c in range(3):
        col[:, :, c] = np.interp(np.clip(t, -0.6, 8.5), PROF_D, prof[:, c])
    return col

VARIANT = os.environ.get('VAR', 'D')
_, _, HA = geom(17.0, 99.3)
HSD_O, _, _ = geom(17.0, 99.3)
MSD_O, _, MA = geom(17.0, 72.8)
HCOL = metal_col(HSD_O, PROFILES[VARIANT])
MCOL = metal_col(MSD_O, PROFILES[VARIANT])

def render(h_ang, m_ang):
    out = R.B.copy()
    out = R.ov(out, R.rotate(HCOL, h_ang), R.rotate(HA, h_ang))
    out = R.ov(out, R.rotate(MCOL, m_ang), R.rotate(MA, m_ang))
    out = R.ov(out, R.M, R.hub_a)
    return np.clip(out, 0, 255).astype(np.uint8)

def angles(hour, minute):
    return (hour % 12) * 30 + minute * 0.5, minute * 6.0

def wide(img):
    return cv2.resize(img[400:660, 820:1090], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

POSES = [('recomposite_original', 0, 61.5), ('0900', 270, 0), ('1010', 30*10+0.5*10, 60), ('0440', 30*4+0.5*40, 6*40), ('0735', 30*7+0.5*35, 6*35)]

if __name__ == '__main__':
    outdir = os.environ.get('OUT', '.')
    os.makedirs(outdir, exist_ok=True)
    for name, hh, mmn in POSES:
        p = render(hh, mmn)
        fn = name if name == 'recomposite_original' else 'preview_' + name
        cv2.imwrite(f'{outdir}/{fn}.png', p)
        cv2.imwrite(f'{outdir}/wide_{fn}.png', wide(p))
    cv2.imwrite(f'{outdir}/background_plate.png', np.clip(R.B, 0, 255).astype(np.uint8))
    print('done', VARIANT)
