#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import shutil
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--post-dir", required=True)
    ap.add_argument("--base-dir", default=None)
    ap.add_argument("--patch", default=None)
    ap.add_argument("--lam-wise", type=float, default=0.0)
    ap.add_argument("--patch-scale", type=float, default=1.0)
    ap.add_argument("--lam-router-qk", type=float, default=0.0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for fn in os.listdir(args.post_dir):
        if fn != "model.safetensors" and os.path.isfile(os.path.join(args.post_dir, fn)):
            shutil.copy2(os.path.join(args.post_dir, fn), os.path.join(args.out_dir, fn))

    post_st = os.path.join(args.post_dir, "model.safetensors")
    base_st = os.path.join(args.base_dir, "model.safetensors") if args.base_dir else None
    patch_tensors = load_file(args.patch) if args.patch else {}

    out_tensors = {}
    total_params = 0
    changed_scalars = 0
    changed_tensors = 0

    with safe_open(post_st, framework="pt", device="cpu") as fp:
        fb = safe_open(base_st, framework="pt", device="cpu") if (base_st and (abs(args.lam_wise) > 1e-9 or abs(args.lam_router_qk) > 1e-9)) else None
        try:
            for k in fp.keys():
                tp = fp.get_tensor(k)
                total_params += tp.numel()
                dtype = tp.dtype
                modified = False
                wf = tp.float()

                lam = 0.0
                if fb is not None and "embed_tokens" not in k:
                    lam = args.lam_wise
                    if abs(args.lam_router_qk) > 1e-9 and (".gate." in k or "expert_bias" in k or "q_layernorm" in k or "k_layernorm" in k):
                        lam = args.lam_router_qk
                if abs(lam) > 1e-9:
                    tb = fb.get_tensor(k).float()
                    wf = wf + lam * (wf - tb)
                    modified = True

                if k in patch_tensors and abs(args.patch_scale) > 1e-9:
                    vp = patch_tensors[k].float()
                    wf = wf + args.patch_scale * (vp - tp.float())
                    modified = True

                if modified:
                    t_new = wf.to(dtype=dtype)
                    nd = int((t_new != tp).sum().item())
                    if nd > 0:
                        changed_scalars += nd
                        changed_tensors += 1
                    out_tensors[k] = t_new
                else:
                    out_tensors[k] = tp
        finally:
            if fb is not None:
                fb.__exit__(None, None, None)

    out_st = os.path.join(args.out_dir, "model.safetensors")
    save_file(out_tensors, out_st)
    manifest = {
        "lam_wise": args.lam_wise,
        "patch": args.patch,
        "patch_scale": args.patch_scale,
        "lam_router_qk": args.lam_router_qk,
        "total_params": total_params,
        "changed_tensors": changed_tensors,
        "changed_scalars": changed_scalars,
        "pct_changed": round(100.0 * changed_scalars / max(total_params, 1), 6),
        "model_safetensors_sha256": sha256_file(out_st),
    }
    with open(os.path.join(args.out_dir, "surgery_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
