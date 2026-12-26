import numpy as np, cv2
PIV = np.array([955.2, 539.8])
HOUR_ANG = 0.0
MIN_ANG = 61.5

def axes(theta_deg):
    th = np.deg2rad(theta_deg)
    d = np.array([np.sin(th), -np.cos(th)])   # along hand, toward tip
    n = np.array([np.cos(th), np.sin(th)])    # to the right
    return d, n

def to_local(xy, theta_deg):
    d, n = axes(theta_deg)
    rel = xy - PIV
    return rel @ n, rel @ d  # u, v

def grid_local(theta_deg, H=1080, W=1920):
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    xy = np.stack([xs, ys], -1)
    return to_local(xy, theta_deg)

def sd_round_rect(u, v, half_w, v0, v1, r):
    """signed distance to rounded rectangle centered u=0, from v0 to v1, corner radius r. negative inside."""
    cy = (v0 + v1) / 2
    hy = (v1 - v0) / 2
    qx = np.abs(u) - (half_w - r)
    qy = np.abs(v - cy) - (hy - r)
    outside = np.sqrt(np.maximum(qx, 0)**2 + np.maximum(qy, 0)**2)
    inside = np.minimum(np.maximum(qx, qy), 0)
    return outside + inside - r
