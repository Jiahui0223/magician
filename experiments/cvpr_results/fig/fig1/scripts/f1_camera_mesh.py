"""Procedural DSLR-style camera mesh for the Fig. 1 camera markers (numpy only).
Local frame = PyTorch3D camera frame (+x left, +y up, +z viewing direction), unit = `size` scene units; the optical centre is the origin
(lens in front, body behind). Parts: rounded body, pentaprism hump, hand grip, shutter button, lens mount ring, lens barrel, focus ring,
front ring, glass. Hard edges on the body parts (vertices duplicated per face), smooth sides on the cylinders.
camera_mesh(R, T, size, body_rgb) -> verts [N,3] world, faces [M,3], vertex colours [N,3]."""
import numpy as np

SILVER, BLACK, DARK, GLASS = (0.74, 0.76, 0.79), (0.09, 0.09, 0.10), (0.22, 0.23, 0.25), (0.16, 0.27, 0.42)


def _rounded_rect(w, h, r, n=5):
    """counter-clockwise outline of a rounded rectangle centred at 0 (x, y)."""
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for a in np.linspace(a0, a0 + 90, n):
            t = np.deg2rad(a)
            pts.append((cx + r * np.cos(t), cy + r * np.sin(t)))
    return np.array(pts)


def _extrude(poly, z0, z1, x0=0.0, y0=0.0, hard=True):
    """prism from a convex CCW polygon (x, y) between z0 < z1: hard-edged side quads + fan caps."""
    P = np.asarray(poly, np.float64) + np.array([x0, y0])
    n = len(P)
    V, F = [], []
    for i in range(n):                                                   # side quads, own vertices (flat shading)
        j = (i + 1) % n
        b = len(V)
        V += [(*P[i], z0), (*P[j], z0), (*P[j], z1), (*P[i], z1)]
        F += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    for z, flip in ((z1, False), (z0, True)):                            # caps
        b = len(V)
        V += [(*p, z) for p in P]
        c = len(V)
        V.append((*P.mean(0), z))
        for i in range(n):
            j = (i + 1) % n
            F.append((c, b + i, b + j) if not flip else (c, b + j, b + i))
    return np.array(V), np.array(F)


def _cylinder(r0, r1, z0, z1, n=28, cap0=True, cap1=True):
    """frustum of a cone along z (smooth sides)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring0 = np.stack([r0 * np.cos(a), r0 * np.sin(a), np.full(n, z0)], 1)
    ring1 = np.stack([r1 * np.cos(a), r1 * np.sin(a), np.full(n, z1)], 1)
    V = list(ring0) + list(ring1)
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, n + j), (i, n + j, n + i)]
    for ring, z, flip, on in ((ring1, z1, False, cap1), (ring0, z0, True, cap0)):
        if not on:
            continue
        b = len(V)
        V += list(ring)
        c = len(V)
        V.append((0, 0, z))
        for i in range(n):
            j = (i + 1) % n
            F.append((c, b + i, b + j) if not flip else (c, b + j, b + i))
    return np.array(V), np.array(F)


def _cylinder_y(r, y0, y1, x, z, n=16):
    V, F = _cylinder(r, r, y0, y1, n)
    return V[:, [0, 2, 1]] * np.array([1, 1, 1]) + np.array([x, 0, z]), F[:, ::-1]


def local_parts(body_rgb):
    body = np.asarray(body_rgb, np.float64)
    parts = []
    parts.append((*_extrude(_rounded_rect(1.30, 0.78, 0.13), -0.50, -0.04), body))                    # body
    prism = np.array([(-0.27, 0.0), (0.27, 0.0), (0.16, 0.22), (-0.16, 0.22)])
    parts.append((*_extrude(prism, -0.40, -0.14, y0=0.38), body * 0.82))                               # pentaprism hump
    parts.append((*_extrude(_rounded_rect(0.26, 0.70, 0.10), -0.04, 0.12, x0=-0.50, y0=-0.02), body * 0.70))  # grip (camera right)
    v, f = _cylinder_y(0.055, 0.38, 0.45, -0.50, -0.18)
    parts.append((v, f, np.array(SILVER)))                                                             # shutter button
    parts.append((*_cylinder(0.31, 0.31, -0.04, 0.03), np.array(SILVER)))                             # mount ring
    parts.append((*_cylinder(0.28, 0.28, 0.03, 0.40, cap0=False), np.array(BLACK)))                   # barrel
    parts.append((*_cylinder(0.305, 0.305, 0.14, 0.27), np.array(DARK)))                              # focus ring
    parts.append((*_cylinder(0.30, 0.32, 0.40, 0.50, cap1=False), np.array(BLACK)))                   # front ring (flared)
    parts.append((*_cylinder(0.26, 0.26, 0.47, 0.475), np.array(GLASS)))                              # glass
    return parts


def camera_mesh(R, T, size, body_rgb):
    R = np.asarray(R, np.float64)
    C = -np.asarray(T, np.float64) @ R.T
    V, F, Cl = [], [], []
    off = 0
    for v, f, col in local_parts(body_rgb):
        V.append(C + size * (v @ R.T))                                   # local (x, y, z) -> world: x X + y Y + z Z, X Y Z = columns of R
        F.append(f + off)
        Cl.append(np.repeat(np.clip(np.asarray(col)[None], 0, 1), len(v), 0))
        off += len(v)
    return np.concatenate(V), np.concatenate(F), np.concatenate(Cl)
