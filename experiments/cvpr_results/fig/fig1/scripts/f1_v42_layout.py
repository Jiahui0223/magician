"""Fig. 1 teaser V4.2 (user, 2026-11-14: compact like V4b, no empty space, blue-dominant views): page geometry (numpy only).
Five tiles that fill the page, separated by straight seams that all lean the same way (a slight 'italic' slant):
  A left (Alhambra) | B middle top (Dunnottar) / C middle bottom (Pantheon) | D (Eiffel) | E (Redeemer), D and E = two tall strips.
Inches, origin top-left, y down."""
import numpy as np

FIG_W, FIG_H = 6.875, 2.62
GAP = 0.035
SLANT = 0.14                                                             # x shift of a vertical seam from top to bottom (inches)
TOPS = (2.40, 4.70, 5.86)                                                # x of the three vertical seams at y = 0
H_LEFT, H_RIGHT = 1.31, 1.22                                             # middle seam: y at the left / right vertical seam


def vx(i, y):
    return TOPS[i] - SLANT * np.asarray(y) / FIG_H


def hy(x):
    x0, x1 = vx(0, H_LEFT), vx(1, H_RIGHT)
    return H_LEFT + (H_RIGHT - H_LEFT) * (np.asarray(x) - x0) / (x1 - x0)


def _cross(i):
    """intersection of the middle seam with vertical seam i (0 or 1), by fixed-point iteration."""
    y = H_LEFT if i == 0 else H_RIGHT
    for _ in range(20):
        y = float(hy(vx(i, y)))
    return float(vx(i, y)), y


def region(slot):
    H = FIG_H
    if slot == "A":
        return np.array([[0, 0], [vx(0, 0), 0], [vx(0, H), H], [0, H]])
    if slot == "D":
        return np.array([[vx(1, 0), 0], [vx(2, 0), 0], [vx(2, H), H], [vx(1, H), H]])
    if slot == "E":
        return np.array([[vx(2, 0), 0], [FIG_W, 0], [FIG_W, H], [vx(2, H), H]])
    (xa, ya), (xb, yb) = _cross(0), _cross(1)
    if slot == "B":
        return np.array([[vx(0, 0), 0], [vx(1, 0), 0], [xb, yb], [xa, ya]])
    return np.array([[xa, ya], [xb, yb], [vx(1, H), H], [vx(0, H), H]])


def bbox(slot, pad=0.06):
    p = region(slot)
    x0, y0 = max(p[:, 0].min() - pad, 0), max(p[:, 1].min() - pad, 0)
    x1, y1 = min(p[:, 0].max() + pad, FIG_W), min(p[:, 1].max() + pad, FIG_H)
    return x0, y0, x1 - x0, y1 - y0


def inside(slot, pts, margin=0.0):
    from matplotlib.path import Path
    poly = region(slot)
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    ok = Path(poly).contains_points(pts)
    if margin > 0:                                                       # distance to the polygon edges
        d = np.full(len(pts), np.inf)
        for a, b in zip(poly, np.roll(poly, -1, 0)):
            ab = b - a
            t = np.clip(((pts - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
            d = np.minimum(d, np.linalg.norm(pts - (a + t[:, None] * ab), axis=1))
        ok &= d >= margin
    return ok


def seams():
    """seam polylines (inches) for drawing."""
    H = FIG_H
    out = [np.array([[vx(i, -0.05), -0.05], [vx(i, H + 0.05), H + 0.05]]) for i in range(3)]
    out.append(np.array([_cross(0), _cross(1)]))
    return out


if __name__ == "__main__":
    for s in "ABCDE":
        x0, y0, w, h = bbox(s)
        print(s, "bbox", round(x0, 3), round(y0, 3), round(w, 3), round(h, 3), "render H W", int(round(h * 600)), int(round(w * 600)))
