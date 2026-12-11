"""Fig. 1 teaser V4 (collage of left-panel-style scenes, user 2026-11-14): page geometry shared by the render planner, the camera
picker and the composer (numpy only). Inches, origin top-left, y down. Four slots separated by flowing curves:
  A left (tall, hero)        x < x1(y)
  B middle top               x1(y) < x < x2(y), y < yh(x)
  C middle bottom            x1(y) < x < x2(y), y > yh(x)
  D right (portrait)         x > x2(y)
x1 / x2 are gentle S curves over the height, yh a wave across the middle column."""
import numpy as np

FIG_W, FIG_H = 6.875, 2.62
GAP = 0.035                                                              # white seam width (inches)


def x1(y):
    return 2.40 + 0.15 * np.sin(2 * np.pi * 0.85 * y / FIG_H + 0.4)


def x2(y):
    return 4.98 + 0.15 * np.sin(2 * np.pi * 0.85 * y / FIG_H + 2.6)


def yh(x):
    return 1.30 + 0.10 * np.sin(2 * np.pi * (x - 2.3) / 2.7 + 0.5)


def _ys(n=200):
    return np.linspace(0, FIG_H, n)


def region(slot, n=200):
    """closed polygon (inches) of the visible part of a slot."""
    y = _ys(n)
    if slot == "A":
        return np.concatenate([[[0, 0]], np.stack([x1(y), y], 1), [[0, FIG_H]]])
    if slot == "D":
        return np.concatenate([np.stack([x2(y), y], 1), [[FIG_W, FIG_H], [FIG_W, 0]]])
    # middle column split by the wave yh: walk the left curve, the wave and the right curve
    if slot == "B":                                                      # top edge closes the polygon
        left = [(x1(t), t) for t in y if t <= yh(x1(t))]                 # top -> wave
        right = [(x2(t), t) for t in y[::-1] if t <= yh(x2(t))]          # wave -> top
        wave = [(x, yh(x)) for x in np.linspace(left[-1][0], right[0][0], n)]
        return np.array(left + wave + right)
    left = [(x1(t), t) for t in y if t >= yh(x1(t))]                     # wave -> bottom (bottom edge closes to the right curve)
    right = [(x2(t), t) for t in y[::-1] if t >= yh(x2(t))]              # bottom -> wave
    wave = [(x, yh(x)) for x in np.linspace(right[-1][0], left[0][0], n)]
    return np.array(left + right + wave)


def bbox(slot, pad=0.06):
    """render box (x0, y0, w, h) in inches: the region's bounding box plus a little bleed under the seams."""
    p = region(slot)
    x0, y0 = max(p[:, 0].min() - pad, 0), max(p[:, 1].min() - pad, 0)
    x1_, y1_ = min(p[:, 0].max() + pad, FIG_W), min(p[:, 1].max() + pad, FIG_H)
    return x0, y0, x1_ - x0, y1_ - y0


def inside(slot, pts_in, margin=0.0):
    """points (inches) inside the visible region, at least `margin` inches from its border."""
    from matplotlib.path import Path
    poly = region(slot)
    path = Path(poly)
    pts = np.asarray(pts_in, np.float64).reshape(-1, 2)
    ok = path.contains_points(pts)
    if margin > 0:
        d = np.min(np.linalg.norm(pts[:, None, :] - poly[None, :, :], axis=-1), axis=1)
        ok &= d >= margin
    return ok


if __name__ == "__main__":
    for s in "ABCD":
        x0, y0, w, h = bbox(s)
        print(s, "bbox in", round(x0, 3), round(y0, 3), round(w, 3), round(h, 3), "px @600dpi", int(round(h * 600)), int(round(w * 600)))
