import numpy as np, cv2, os
import render_v7 as V7
import render_v4b as R

# v8: roles swapped relative to v7.
# v7 used the LONGER outline (v 17.0..99.3) as the hour hand and the SHORTER
# outline (v 17.0..72.8) as the minute hand. On a real clock the hour hand is
# the shorter one, so v8 assigns:
#   shorter outline -> hour hand   (hour angle)
#   longer outline  -> minute hand (minute angle)
# Each outline keeps its own drawn length; the v7 darker metallic profile (D)
# is unchanged on both hands. Nothing is clipped to glass/bezel/case.

_, _, SHORT_A = V7.geom(17.0, 72.8)
SHORT_SD, _, _ = V7.geom(17.0, 72.8)
LONG_SD, _, LONG_A = V7.geom(17.0, 99.3)
SHORT_COL = V7.metal_col(SHORT_SD, V7.PROFILES['D'])
LONG_COL = V7.metal_col(LONG_SD, V7.PROFILES['D'])

def render(h_ang, m_ang):
    out = R.B.copy()
    # Same stacking as v7 (longer outline underneath, shorter outline on top),
    # so the original art pose stays pixel-identical to v7. Both are hollow
    # outlines, so the shorter hour hand's tip stays visible inside the longer
    # minute hand when they overlap (e.g. 12:00).
    out = R.ov(out, R.rotate(LONG_COL, m_ang), R.rotate(LONG_A, m_ang))
    out = R.ov(out, R.rotate(SHORT_COL, h_ang), R.rotate(SHORT_A, h_ang))
    out = R.ov(out, R.M, R.hub_a)
    return np.clip(out, 0, 255).astype(np.uint8)

def angles(hour, minute):
    return (hour % 12) * 30 + minute * 0.5, minute * 6.0

def wide(img):
    return cv2.resize(img[400:660, 820:1090], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

# Original art pose: longer hand up, shorter hand toward ~2 (61.5 deg).
# With the swapped roles that pose is 2:00 (hour hand at ~61.5, minute hand at 0).
ORIGINAL_POSE = (61.5, 0.0)

if __name__ == '__main__':
    outdir = os.environ.get('OUT', '.')
    os.makedirs(outdir, exist_ok=True)
    p = render(*ORIGINAL_POSE)
    cv2.imwrite(f'{outdir}/recomposite_original.png', p)
    cv2.imwrite(f'{outdir}/wide_recomposite_original.png', wide(p))
    for name, (h, mi) in [('0900', (9, 0)), ('1210', (0, 10)), ('0440', (4, 40)), ('0300', (3, 0)), ('0735', (7, 35)), ('1200', (0, 0))]:
        p = render(*angles(h, mi))
        cv2.imwrite(f'{outdir}/preview_{name}.png', p)
        cv2.imwrite(f'{outdir}/wide_preview_{name}.png', wide(p))
    cv2.imwrite(f'{outdir}/background_plate.png', np.clip(R.B, 0, 255).astype(np.uint8))
    print('done')
