"""Fig. 2, scene selection (magician env, light GPU rasterisation only, read-only): oblique textured renders of all 14 Table 1
scenes with the simulator's renderer settings, 4 azimuths each, so the figure scene can be chosen by look + results.
Output: work_dirs/cvpr_results/figs/fig2/thumbs/<scene>_az<k>.jpg and render npz (rgb, world xyz per pixel) for reuse."""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
sys.path.insert(0, os.path.join(REPO, "experiments", "exp3b_macaronspp_transfer"))
import m_magician_replay as RP  # noqa: E402
np, torch, P = RP.np, RP.torch, RP.P
from macarons.utility.macarons_utils import get_rgb_renderer, adjust_contrast, transpose_channels  # noqa: E402
from pytorch3d.renderer import FoVPerspectiveCameras, look_at_view_transform  # noqa: E402
from PIL import Image  # noqa: E402

OUT = os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "thumbs")
EP = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "episodes", "V3-T0-D1")


def load(scene, dev):
    params = RP.load_params(os.path.join(P.MAGICIAN_CLEAN_ROOT, "configs", "macarons", "macarons_default_training_config.json"))
    sdir = P.scene_dir(scene)
    sj = json.load(open(os.path.join(sdir, "settings.json")))
    obj = sorted(glob.glob(os.path.join(sdir, "*.obj")))[0]
    mesh = RP.load_scene(obj, params.scene_scale_factor, dev, mirror=False, mirrored_axis=None)
    lo = 10.0 * np.asarray(sj["scene"]["x_min"], np.float64)
    hi = 10.0 * np.asarray(sj["scene"]["x_max"], np.float64)
    return params, sj, mesh, lo, hi


def render(mesh, params, contrast, R, T, H, W, dev):
    """rgb uint8 [H,W,3], world float32 [H,W,3], hit bool [H,W], camera."""
    cam = FoVPerspectiveCameras(R=R, T=T, zfar=params.zfar, device=dev)
    rnd = get_rgb_renderer(H, W, params.ambient_light_intensity, cam, dev, max_faces_per_bin=600000)
    verts, faces = mesh.verts_packed(), mesh.faces_packed()
    with torch.no_grad():
        images, frag = rnd(mesh, cameras=cam)
        rgb = transpose_channels(adjust_contrast(transpose_channels(images[..., :3], True), contrast), False)[0].clamp(0, 1)
        p2f = frag.pix_to_face[0, ..., 0]
        hit = p2f >= 0
        world = (frag.bary_coords[0, ..., 0, :, None] * verts[faces[p2f.clamp(min=0)]]).sum(-2)
    out = (rgb.cpu().numpy() * 255).round().astype(np.uint8), world.float().cpu().numpy(), hit.cpu().numpy(), cam
    del rnd, images, frag
    torch.cuda.empty_cache()
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device("cuda")
    scenes = sys.argv[1:] or sorted({os.path.basename(f).rsplit("_s", 1)[0] for f in glob.glob(os.path.join(EP, "*.json"))})
    for s in scenes:
        params, sj, mesh, lo, hi = load(s, dev)
        c, ext = 0.5 * (lo + hi), hi - lo
        rad = 0.5 * float(np.linalg.norm(ext[[0, 2]]))
        d = 1.9 * max(rad, 0.9 * float(ext[1]))
        for k in range(4):
            a = np.deg2rad(45 + 90 * k)
            eye = (c[0] + d * np.cos(a), c[1] + 0.55 * d, c[2] + d * np.sin(a))
            R, T = look_at_view_transform(eye=(eye,), at=(tuple(c),), up=((0.0, 1.0, 0.0),), device=dev)
            rgb, world, hit, _ = render(mesh, params, float(sj["camera"]["contrast_factor"]), R, T, 540, 960, dev)
            rgb[~hit] = 255
            Image.fromarray(rgb).save(os.path.join(OUT, f"{s}_az{k}.jpg"), quality=92)
        print(s, "roi extent", np.round(ext, 1), flush=True)
        del mesh
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
