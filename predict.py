"""Run a retrained NITO-3D model on one or more problem files.

Examples
  python predict.py --model oat-trained-23M --input examples/cantilever.npz --out predictions/
  python predict.py --model nito-trained --input problems/*.npz --out predictions/ --device cpu
  python predict.py --list

Each input .npz holds one problem (see nito_retrained/problem.py for the two accepted layouts).
Each output <out>/<input stem>.npz holds
  density   float32 (nx, ny, nz)  predicted element densities in [0, 1] (raw sigmoid output, not binarised)
  shape, vf, model                 copied for reference
"""
import argparse
import os
import time

import numpy as np

from nito_retrained import MODELS, Problem, load_model, predict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODELS), help="which baseline to run")
    ap.add_argument("--input", nargs="+", help="problem .npz file(s)")
    ap.add_argument("--out", default="predictions", help="output directory (default: predictions/)")
    ap.add_argument("--device", default=None, help="cuda, cuda:1, cpu ... (default: cuda if available)")
    ap.add_argument("--weights-dir", default=None,
                    help="local weights folder <dir>/<model>/{config.json,model.safetensors}; "
                         "default: download from Hugging Face")
    ap.add_argument("--repo-id", default=None, help="Hugging Face repo with the weights (default: NITO_HF_REPO or the built-in id)")
    ap.add_argument("--chunk", type=int, default=262144, help="query points per forward pass (lower it if out of memory)")
    ap.add_argument("--list", action="store_true", help="list the available models and exit")
    a = ap.parse_args()

    if a.list:
        for name, desc in MODELS.items():
            print(f"{name:18s} {desc}")
        return
    if not a.model or not a.input:
        ap.error("--model and --input are required")

    kw = {"repo_id": a.repo_id} if a.repo_id else {}
    model = load_model(a.model, device=a.device, weights_dir=a.weights_dir, **kw)
    print(model, flush=True)
    os.makedirs(a.out, exist_ok=True)
    for path in a.input:
        problem = Problem.from_npz(path)
        t0 = time.perf_counter()
        density = predict(model, problem, chunk=a.chunk)
        dt = time.perf_counter() - t0
        out = os.path.join(a.out, os.path.splitext(os.path.basename(path))[0] + ".npz")
        np.savez_compressed(out, density=density, shape=problem.shape, vf=np.float64(problem.vf), model=a.model)
        print(f"{path}: {'x'.join(map(str, problem.shape))}, vf {problem.vf:.3f} -> mean density "
              f"{density.mean():.3f} ({dt:.2f} s) -> {out}", flush=True)


if __name__ == "__main__":
    main()
