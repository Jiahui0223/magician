"""EXP9 Table 4 (RayForge conditioning ablation of V3-T0) -- model side, implementation option (b): an experiment-local subclass of
the frozen seen2scene.v3.model.V3Model; nothing under seen2scene/v3 is edited.

Variant switch: model_cfg["cond"] = {"latent": bool, "explicit": bool} (absent -> both true = V3-T0). It travels inside every
EMA checkpoint the unchanged trainer writes (ema_<step>.pt stores model_cfg), so load_core() below rebuilds the right class.

  full              (no "cond" key)           -> seen2scene.v3.model.V3Model itself (bitwise the frozen T0 path)
  t4_explicit_only  latent false, explicit true -> rays = None (no LatentRayEncoder, no 64-d rf); U-Net input 2 + 11 + 1 = 14
  t4_latent_only    latent true,  explicit false -> the 11 explicit-geometry channels ch are dropped; U-Net input 2 + 64 + 1 = 67

Construction (audit B_table4.md §4.2): the T0 V3Model is built first (same modules, same order, same RNG consumption as T0 under
the caller's torch.manual_seed(seed)); then it is pruned: explicit-only sets self.rays = None; both ablations replace unet.inp by a
fresh Conv2d(n_in, 64, 3, padding=1) (all other args / device / dtype copied from the original layer) created right after
torch.manual_seed(inp_seed). The replacement is created inside torch.random.fork_rng, so the global CPU RNG state after
construction equals the one after building T0 (the trainer re-seeds per rank right after anyway; the planner's RNG stream is
unaffected). Every other parameter / buffer is bitwise the T0 initial value. The 3D VAE (encoder + decoder) is kept in every
arm, so L_recon + beta * KL and the total-loss definition are those of T0; in explicit-only the VAE gets no L_FM gradient.

view_cond (§4.3): the valid column channel is always kept; with latent disabled self.rays is never called (and no activation
checkpoint is created); explicit channels are cast to the dtype the latent ray features would have had (rf.dtype in T0 = the
autocast dtype of the device when autocast is on, else the parameter dtype), so cond has the T0 dtype in every arm.
Data, losses, predictor, geometry, decoding, planner and evaluator are unchanged.
"""
import hashlib
import io

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from seen2scene.v3 import model as V3

GH, GW, GW_PAD = V3.GH, V3.GW, V3.GW_PAD

ARMS = {"t4_explicit_only": {"latent": False, "explicit": True},
        "t4_latent_only": {"latent": True, "explicit": False}}


def cond_of(cfg):
    """{"latent", "explicit"} flags of a model config (missing key / field -> True, i.e. the T0 behaviour)."""
    c = cfg.get("cond") or {}
    return {"latent": bool(c.get("latent", True)), "explicit": bool(c.get("explicit", True))}


def n_cond_channels(cfg):
    c = cond_of(cfg)
    return (cfg["proj_ch"] if c["explicit"] else 0) + (cfg["ray"]["out_ch"] if c["latent"] else 0) + 1


class V3ModelT4(V3.V3Model):
    def __init__(self, cfg, inp_seed=0):
        super().__init__(cfg)                                   # the complete T0 construction first (RNG order unchanged)
        if self.xa:
            raise ValueError("Table 4 variants are defined on V3-T0 only (xattn.enabled must be false)")
        c = cond_of(cfg)
        if not (c["latent"] or c["explicit"]):
            raise ValueError("at least one conditioning branch must be enabled")
        self.cond_latent, self.cond_explicit = c["latent"], c["explicit"]
        self.cond_ch = (self.proj_ch if self.cond_explicit else 0) + (self.ray_ch if self.cond_latent else 0) + 1
        if not self.cond_latent:
            self.rays = None                                    # nn.Module.__setattr__: _modules["rays"] = None (no keys, no params)
        if not (self.cond_latent and self.cond_explicit):
            old = self.unet.inp
            with torch.random.fork_rng(devices=[]):             # CPU generator only (the model is built on the CPU)
                torch.manual_seed(inp_seed)
                new = nn.Conv2d(self.x_ch + self.cond_ch, old.out_channels, old.kernel_size, stride=old.stride, padding=old.padding,
                                dilation=old.dilation, groups=old.groups, bias=old.bias is not None, padding_mode=old.padding_mode,
                                device=old.weight.device, dtype=old.weight.dtype)
            self.unet.inp = new

    def _rf_dtype(self, device):
        """dtype the latent ray features would have had here (output of the ray encoder's fc layer)."""
        if torch.is_autocast_enabled(device.type):
            return torch.get_autocast_dtype(device.type)
        return self.unet.inp.weight.dtype

    def view_cond(self, h, o, d, tcap, ch, mem=None):
        """o [V, 3], d [V, R, 3], tcap [V, R], ch [V, 11, R] -> cond [V, cond_ch, 64, 128] (T0 layout with the disabled block removed:
        [ch (11, explicit)] + [rf (64, latent)] + [valid column (1)]). ch is still computed and passed by the callers; it is only
        ignored when explicit is false."""
        V, R = d.shape[:2]
        rf = None
        if self.cond_latent:
            args = (h["mu"], h["valid8"], h["ext"], o[:, None].expand(V, R, 3).reshape(-1, 3), d.reshape(-1, 3), tcap.reshape(-1))
            if self.training and torch.is_grad_enabled() and self.rays_ckpt:
                rf = torch.utils.checkpoint.checkpoint(self.rays, *args, use_reentrant=False)
            else:
                rf = self.rays(*args)
            dt = rf.dtype
        else:
            dt = self._rf_dtype(ch.device)
        parts = []
        if self.cond_explicit:
            parts.append(ch.to(dt))
        if rf is not None:
            parts.append(rf.reshape(V, R, -1).transpose(1, 2))
        c = torch.cat(parts, 1).reshape(V, -1, GH, GW)
        c = F.pad(c, (0, GW_PAD - GW))
        valid = torch.zeros(V, 1, GH, GW_PAD, device=c.device, dtype=c.dtype)
        valid[..., :GW] = 1
        return torch.cat([c, valid], 1)


def build(cfg, inp_seed=0):
    """Model of a config: a config with a "cond" key -> V3ModelT4 (even with both flags true); without it -> the frozen V3Model.
    The caller seeds torch first (trainer.make_model / the train_t4.py hook: torch.manual_seed(seed))."""
    return V3ModelT4(cfg, inp_seed) if "cond" in cfg else V3.V3Model(cfg)


def describe(model):
    cond = {"latent": getattr(model, "cond_latent", True), "explicit": getattr(model, "cond_explicit", True)}
    return {"class": type(model).__name__, "cond": cond, "cond_ch": model.cond_ch, "unet_in_ch": model.unet.inp.in_channels,
            "rays": model.rays is not None, "params": V3.param_counts(model)}


def core_from_ckpt(ck, device, steps=10):
    """EMA checkpoint dict of the trainer -> (model, V3Predictor): seen2scene.v3.predictor.load_core with build() (strict load)."""
    from seen2scene.v3.predictor import V3Predictor
    model = build(ck["model_cfg"]).to(device)
    model.load_state_dict(ck["ema"])                            # strict=True
    model.eval()
    return model, V3Predictor(model, device, steps)


def load_core(ckpt_path, device, steps=10, expect_sha=None):
    """Drop-in for seen2scene.v3.predictor.load_core (same sha check, map_location, strict EMA load, eval, predictor)."""
    raw = open(ckpt_path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    if expect_sha is not None and sha != expect_sha:
        raise RuntimeError(f"checkpoint sha {sha} != expected {expect_sha}")
    ck = torch.load(io.BytesIO(raw), map_location=device)
    model, pred = core_from_ckpt(ck, device, steps)
    return model, pred, sha
