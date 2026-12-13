#!/usr/bin/env python3
import argparse
import os
import shutil
import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--patch", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for fn in os.listdir(args.base_dir):
        if fn != "model.safetensors" and os.path.isfile(os.path.join(args.base_dir, fn)):
            shutil.copy2(os.path.join(args.base_dir, fn), os.path.join(args.out_dir, fn))
    base = load_file(os.path.join(args.base_dir, "model.safetensors"))
    patch = load_file(args.patch)
    changed = 0
    for k, v in patch.items():
        if k not in base:
            raise KeyError(k)
        v_cast = v.to(dtype=base[k].dtype)
        changed += int((base[k] != v_cast).sum().item())
        base[k] = v_cast
    save_file(base, os.path.join(args.out_dir, "model.safetensors"))
    print(f"wrote {args.out_dir}/model.safetensors ({len(patch)} tensors patched, {changed} exact scalar diffs)")


if __name__ == "__main__":
    main()
