"""Fig. 1 v2.1 / v2.2 / v3: magnifier inset of one decision step (magician env, light rasterisation, read-only, no model inference).
Same eye as the left-panel camera (npz of f1_render_left.py), aimed at the decision camera, field of view / ZOOM: a true close-up of the
same view. Draw data: the display curve (f1_render_left.fillet_path, same parameters), the current camera and the legal candidate
frustums of that step (svc legal_R / legal_T), all projected with the inset camera; the inset's outline projected into the main image
(corners at the target depth) for the zoom box; and, for the v3 skin, the first-observation step of every inset pixel (f1_skin.seen,
same stored depth records). Output: work_dirs/cvpr_results/figs/fig1/inset/<left>_t<step>_<tag>.npz"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f1_render_left as FL  # noqa: E402
import f1_skin as SK  # noqa: E402
np, torch = FL.np, FL.torch
from pytorch3d.renderer import FoVPerspectiveCameras, look_at_view_transform  # noqa: E402
from PIL import Image  # noqa: E402

OUT = os.path.join(FL.REPO, "work_dirs", "cvpr_results", "figs", "fig1", "inset")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--zoom", type=float, default=3.0)
    ap.add_argument("--size", type=int, nargs=2, default=[420, 810])
    ap.add_argument("--ss", type=int, default=2)
    ap.add_argument("--aim", type=float, nargs=3, default=[0, 0, 0], help="offset of the aim point from the decision camera (scene units)")
    ap.add_argument("--cand_scale", type=float, default=1.0, help="candidate frustum depth relative to the left-panel frustums")
    ap.add_argument("--glyph", type=float, default=0.0, help="size (scene units) of the solid camera models; 0 = none")
    ap.add_argument("--view_dist", type=float, default=0.0, help=">0: own viewpoint at this distance from the aim (else the main eye)")
    ap.add_argument("--view_az", type=float, default=45.0)
    ap.add_argument("--view_el", type=float, default=35.0)
    ap.add_argument("--view_fov", type=float, default=30.0)
    ap.add_argument("--aim_cands", type=int, nargs="*", default=[], help="aim at the mean centre of these legal candidates")
    ap.add_argument("--skin", default="", help="method for the first-observation skin (V3-T0-D1 / MAG-B); empty = no skin")
    ap.add_argument("--tag", default="v21")
    a = ap.parse_args()
    dev = torch.device("cuda")
    os.makedirs(OUT, exist_ok=True)
    L0 = np.load(os.path.join(FL.OUT, a.left + ".npz"))
    m0 = json.loads(str(L0["meta"]))
    scene, k = m0["scene"], m0["start"]
    params, sj, mesh = FL.load_scene(scene, dev)
    FL.pad_texture(mesh, m0.get("pad_tex", 0.75))
    Rs, Ts, Cs, cov = FL.trajectory(scene, k)
    z = np.load(os.path.join(FL.RUN, "svc", f"V2M_{scene}_s{k}_r0", f"svc_{scene}_s{k}_t{a.step}.npz"))
    aim = np.asarray(z["cam_center"], np.float64) + np.asarray(a.aim)
    eye = np.asarray(L0["eye"], np.float64)
    fov = float(L0["fov"]) / a.zoom
    if a.view_dist > 0:                                                  # own close-up viewpoint (separates the candidate moves)
        if a.aim_cands:
            aim = np.asarray(z["legal_center"], np.float64)[a.aim_cands].mean(0) + np.asarray(a.aim)
        el, th = np.deg2rad(a.view_el), np.deg2rad(a.view_az)
        eye = aim + a.view_dist * np.array([np.cos(el) * np.cos(th), np.sin(el), np.cos(el) * np.sin(th)])
        fov = a.view_fov
    H, W = a.size[0] * a.ss, a.size[1] * a.ss
    R, T = look_at_view_transform(eye=(tuple(eye),), at=(tuple(aim),), up=((0.0, 1.0, 0.0),), device=dev)
    cam = FoVPerspectiveCameras(R=R, T=T, fov=fov, znear=0.5, zfar=4 * m0["dist"] + 2 * params.zfar, device=dev)
    rgb, hit, world = SK.render_full(mesh, params.ambient_light_intensity, float(sj["camera"]["contrast_factor"]), cam, H, W, dev)

    def proj(p, c=cam, hw=(H, W)):
        p = torch.as_tensor(np.asarray(p, np.float64).reshape(-1, 3), dtype=torch.float32, device=dev)
        return c.transform_points_screen(p, image_size=(hw,))[:, :2].cpu().numpy()

    fsz = m0["fsz"]
    cp, ct, runs, nsp = FL.fillet_path(Cs, m0.get("fillet", 0.38), sharp_steps=tuple(m0.get("sharp_steps", [])))
    out = {"smooth_xy": proj(cp) / a.ss, "smooth_t": ct, "cur_center_xy": proj(z["cam_center"]) / a.ss,
           "cand_xy": proj(np.stack([FL.frustum_world(z["legal_R"][j], z["legal_T"][j], fsz * a.cand_scale) for j in range(len(z["legal_R"]))])).reshape(-1, 5, 2) / a.ss,
           "cur_frus_xy": proj(FL.frustum_world(z["R"], z["T"], fsz * a.cand_scale)) / a.ss,
           "frus_all_xy": proj(np.stack([FL.frustum_world(Rs[t], Ts[t], fsz) for t in range(101)])).reshape(101, 5, 2) / a.ss,
           "traj_xy": proj(Cs) / a.ss, "legal_center": z["legal_center"], "cur_center": z["cam_center"], "step": a.step}
    if a.glyph > 0:                                                      # solid camera models of the candidates and the current pose
        def pz(p_):
            p_ = torch.as_tensor(np.asarray(p_, np.float64).reshape(-1, 3), dtype=torch.float32, device=dev)
            return (cam.transform_points_screen(p_, image_size=((H, W),))[:, :2].cpu().numpy() / a.ss,
                    cam.get_world_to_view_transform().transform_points(p_)[:, 2].cpu().numpy())
        g = FL.glyph_data(pz, eye, list(zip(z["legal_R"], z["legal_T"])) + [(z["R"], z["T"])], a.glyph)
        out.update({f"glyph_{kk}": v for kk, v in g.items()})
    # inset outline in the main image: unproject the inset corners at the aim depth, project with the main camera
    Rm, Tm = look_at_view_transform(eye=(tuple(eye),), at=(tuple(np.asarray(L0["tgt"])),), up=((0.0, 1.0, 0.0),), device=dev)
    camm = FoVPerspectiveCameras(R=Rm, T=Tm, fov=float(L0["fov"]), znear=0.5, zfar=4 * m0["dist"] + 2 * params.zfar, device=dev)
    dz = float(np.linalg.norm(aim - eye))
    corners = torch.tensor([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=torch.float32, device=dev)
    xy_ndc = torch.stack([-(corners[:, 0] - (W - 1) / 2) / ((min(H, W) - 1) / 2), -(corners[:, 1] - (H - 1) / 2) / ((min(H, W) - 1) / 2)], 1)
    pts = cam.unproject_points(torch.cat([xy_ndc, torch.full((4, 1), dz, device=dev)], 1), world_coordinates=True, from_ndc=True)
    out["box_in_main"] = proj(pts.cpu().numpy(), camm, tuple(m0["size"]))
    out["box_check_center"] = proj(aim[None], camm, tuple(m0["size"]))
    if a.skin:
        rd = SK.run_dir(a.skin)
        tag = f"{'V2M' if a.skin != 'MAG-B' else 'MAG-B'}_{scene}_s{k}_r0"
        ep = json.load(open(os.path.join(rd, "episodes", f"ep_{tag}.json")))
        keys = [json.loads(x) if isinstance(x, str) else x for x in ep["executed_keys"]]
        pt = np.load(os.path.join(FL.REPO, "work_dirs", "exp6_v3", "H", "pose_tables", f"{scene}.npz"))
        lut = {tuple(int(x) for x in r): j for j, r in enumerate(pt["idx"])}
        P = world[hit]
        tf = torch.full((P.shape[0],), -1, dtype=torch.long, device=dev)
        for t in range(len(keys)):
            f = os.path.join(rd, "svc", tag, f"svc_{scene}_s{k}_t{t}.npz")
            if os.path.exists(f):
                r_ = np.load(f)
                zb, mk, Rt, Tt = r_["zbuf"], r_["mask"], r_["R"], r_["T"]
            else:
                j = lut[tuple(int(x) for x in keys[t])]
                Rt, Tt = pt["R"][j], pt["T"][j]
                zb, mk = SK.sensor_depth(mesh, Rt, Tt, dev)
            s = SK.seen(P, zb, mk, Rt, Tt, dev)
            tf = torch.where((tf < 0) & s, torch.full_like(tf, t), tf)
        full = torch.full(hit.shape, -2, dtype=torch.long, device=dev)
        full[hit] = tf
        lo = torch.as_tensor(10.0 * np.asarray(sj["scene"]["x_min"]), dtype=world.dtype, device=dev)
        hi = torch.as_tensor(10.0 * np.asarray(sj["scene"]["x_max"]), dtype=world.dtype, device=dev)
        out["tfirst_ss"] = full.cpu().numpy().astype(np.int16)
        out["roi_ss"] = (hit & ((world >= lo) & (world <= hi)).all(-1)).cpu().numpy()
    rgb8 = (rgb.cpu().numpy() * 255).round().astype(np.uint8)
    out.update(rgb_ss=rgb8, hit_ss=hit.cpu().numpy(), ss=a.ss, fov=fov, aim=aim, meta=json.dumps(vars(a)))
    name = f"{a.left}_t{a.step}_{a.tag}"
    np.savez_compressed(os.path.join(OUT, name + ".npz"), **out)
    im = Image.fromarray(np.where(hit.cpu().numpy()[..., None], rgb8, 255).astype(np.uint8)).resize((a.size[1], a.size[0]), Image.LANCZOS)
    im.save(os.path.join(OUT, name + "_preview.jpg"), quality=90)
    print(name, "box in main", np.round(out["box_in_main"]).tolist(), "aim in main", np.round(out["box_check_center"]).tolist(),
          "cur centre in inset", np.round(out["cur_center_xy"]).tolist(), flush=True)


if __name__ == "__main__":
    main()
