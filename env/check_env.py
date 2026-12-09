"""Check a Seen2Map conda environment.

    python env/check_env.py seen2map     # model / training / planner environment
    python env/check_env.py magician     # simulator / evaluator environment

Required packages must import (and, when a GPU is visible, run a small CUDA operation); optional packages are only
reported. Exit code 0 = all required checks passed.
"""
import importlib
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ROLES = {
    # third-party packages imported by the paper pipeline (traced from the trainer, the data loader and both planners)
    "seen2map": {"required": ["torch", "numpy", "scipy", "yaml"],
                 "optional": ["fvdb", "torchsparse", "flash_attn", "vdbfusion", "spconv"]},   # upstream Seen2Scene code only
    # simulator / evaluator side (traced from the outdoor and indoor closed-loop simulators)
    "magician": {"required": ["torch", "numpy", "scipy", "pytorch3d", "trimesh", "lmdb"],
                 "optional": ["diff_gaussian_rasterization", "simple_knn"]},
}


def version(mod):
    return getattr(mod, "__version__", "?")


def main():
    role = sys.argv[1] if len(sys.argv) > 1 else "seen2map"
    if role not in ROLES:
        sys.exit(f"usage: python {sys.argv[0]} seen2map|magician")
    ok = True
    print(f"python {sys.version.split()[0]} ({sys.executable})")
    for name in ROLES[role]["required"]:
        try:
            print(f"  [ok]      {name} {version(importlib.import_module(name))}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  [MISSING] {name}: {type(e).__name__}: {e}")
    for name in ROLES[role]["optional"]:
        try:
            print(f"  [ok]      {name} {version(importlib.import_module(name))} (optional)")
        except Exception as e:  # noqa: BLE001
            print(f"  [-]       {name} not available (optional: {type(e).__name__})")

    import torch
    print(f"  torch CUDA build {torch.version.cuda}, cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        print(f"  GPU 0: {torch.cuda.get_device_name(dev)}, capability {torch.cuda.get_device_capability(dev)}")
        x = torch.randn(256, 256, device=dev)
        ok &= bool(torch.isfinite(x @ x).all())
        if role == "magician":
            from pytorch3d.structures import Meshes
            from pytorch3d.renderer import FoVPerspectiveCameras, MeshRasterizer, RasterizationSettings
            verts = torch.tensor([[[-1.0, -1.0, 3.0], [1.0, -1.0, 3.0], [0.0, 1.0, 3.0]]], device=dev)
            mesh = Meshes(verts=verts, faces=torch.tensor([[[0, 1, 2]]], device=dev))
            rast = MeshRasterizer(cameras=FoVPerspectiveCameras(device=dev),
                                  raster_settings=RasterizationSettings(image_size=64, faces_per_pixel=1))
            hit = int((rast(mesh).pix_to_face >= 0).sum())
            print(f"  pytorch3d rasterizer: {hit} pixels hit")
            ok &= hit > 0
    else:
        print("  (no GPU visible: CUDA checks skipped)")

    if role == "seen2map":
        sys.path.insert(0, REPO)
        try:
            from seen2scene.v3 import trainer  # noqa: F401  (the package keeps importing itself as seen2scene)
            print("  [ok]      seen2scene.v3.trainer imports from the repository")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  [FAIL]    seen2scene.v3.trainer: {type(e).__name__}: {e}")
    print("ENV CHECK", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
