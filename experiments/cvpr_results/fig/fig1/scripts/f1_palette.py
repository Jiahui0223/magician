"""Fig. 1 v3.7 shared palette (compose: seen2scene env; camera render: magician env).
PAL4 = the high-contrast skin colours of v3.4 / v3.5 (blue, green, yellow, orange-red) for the first-observation bins
0-20 | 21-50 | 51-70 | 71-100. traj_cmap(): the path gradient re-coloured to match (user, 2026-11-14): each bin colour sits at the
bin's middle step and the band blends smoothly between them, so a camera on the path and the surface it first sees share a colour."""
from matplotlib.colors import LinearSegmentedColormap, to_rgb

PAL4_HEX = ("#3B6FE0", "#22B573", "#F5B700", "#E4572E")
EDGES = (0, 21, 51, 71, 101)


def traj_cmap(edges=EDGES, pal=PAL4_HEX):
    mids = [0.5 * (e0 + min(e1 - 1, 100)) / 100.0 for e0, e1 in zip(edges[:-1], edges[1:])]
    stops = [(0.0, pal[0])] + [(m, c) for m, c in zip(mids, pal)] + [(1.0, pal[-1])]
    return LinearSegmentedColormap.from_list("traj_pal4", stops)


def pal4_rgb(pal=PAL4_HEX):
    return [to_rgb(c) for c in pal]
