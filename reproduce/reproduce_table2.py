"""Reproduce the NITO-3D Table 2 comparison (results/nito3d_reproduction.md) with the `nito-trained` model.

Protocol: a 3D version of the authors' public evaluate.py (NITO_Public), using their ATOMS solver.
  raw field -> binarise at rho > 0.5 -> compliance vs the dataset topology       (raw)
  5 and 10 steps of the authors' direct SIMP optimisation seeded by the raw field (5 steps, 10 steps)
  CE  = 100 (C_pred - C_ref) / C_ref ;  VFE = 100 |vf_pred - vf| / vf
  E = 1, nu = 0.33, SIMP penalty 3, void 1e-9, move 0.2, filter radius 1.5 elements.
  Outliers (filtered table): problems with |CE| >= 1000 % at any stage are removed from all stages.

Stages (run both, or separately when GPU and CHOLMOD live in different environments):
  --stage infer   GPU recommended; writes <out>/raw_preds.npy   (needs torch)
  --stage solve   CPU; writes <out>/rows.jsonl, summary.txt       (needs the ATOMS deps: scipy,
                  scikit-sparse (CHOLMOD), matplotlib, pyvista, pandas, tqdm). Resumable.

  python reproduce/reproduce_table2.py --data-dir /path/to/NITO3D_data --out runs/table2 --stage infer
  python reproduce/reproduce_table2.py --data-dir /path/to/NITO3D_data --out runs/table2 --stage solve --n-jobs 32

--data-dir must contain the authors' released 3D dataset files: topologies.npy, shapes.npy,
loads.npy, vfs.npy, boundary_conditions.npy (see README, "Reproducing the table").
The solve stage takes about 1 CPU-minute per problem (about 4 h for 2,000 problems on 32 cores).
"""
import argparse
import concurrent.futures as cf
import json
import multiprocessing
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

PUBLISHED = {"raw": (5.95, 0.32, 4.38, 2.40), "5 steps": (0.52, 0.11, 0.96, 0.81), "10 steps": (0.31, 0.077, 0.67, 0.54)}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data-dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--stage", choices=["infer", "solve", "all"], default="all")
ap.add_argument("--split", default=os.path.join(ROOT, "splits", "nito3d_split.json"))
ap.add_argument("--n", type=int, default=None, help="only the first n test problems (quick check)")
ap.add_argument("--device", default=None)
ap.add_argument("--weights-dir", default=None)
ap.add_argument("--n-jobs", type=int, default=1, help="solver worker processes")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

test_idx = np.asarray(json.load(open(args.split))["test_indices"], dtype=np.int64)
if args.n:
    test_idx = test_idx[:args.n]
ld = lambda f: np.load(os.path.join(args.data_dir, f), allow_pickle=True)  # noqa: E731
shapes, loads, vfs, BCs = ld("shapes.npy"), ld("loads.npy"), ld("vfs.npy"), ld("boundary_conditions.npy")

# ------------------------------------------------------------------ inference
if args.stage in ("infer", "all"):
    from nito_retrained import load_model, predict_rows
    model = load_model("nito-trained", device=args.device, weights_dir=args.weights_dir)
    print(model, f"- {len(test_idx)} test problems", flush=True)
    preds, t0 = [], time.time()
    for k, idx in enumerate(test_idx):
        # NITO-3D rows are already in NITO's normalised layout: fed as stored, like the authors' loader.
        p = predict_rows(model, BCs[idx], loads[idx], float(np.ravel(vfs[idx])[0]), shapes[idx])
        preds.append(p.reshape(-1))
        if k % 250 == 0:
            print(f"  inference {k}/{len(test_idx)}", flush=True)
    np.save(os.path.join(args.out, "raw_preds.npy"), np.array(preds + [None], dtype=object)[:-1], allow_pickle=True)
    print(f"inference done in {time.time() - t0:.0f} s", flush=True)
    if args.stage == "infer":
        sys.exit(0)

# ------------------------------------------------------------------ authors' solver (ATOMS)
sys.path.insert(0, os.path.join(ROOT, "third_party", "NITO_Public"))
from ATOMS.MaterialModels import SingleMaterial  # noqa: E402
from ATOMS.geometry import generate_structured_mesh  # noqa: E402
from ATOMS.solver import Solver  # noqa: E402
from ATOMS.utils import filter_3D_structured  # noqa: E402

topologies = ld("topologies.npy")
preds = np.load(os.path.join(args.out, "raw_preds.npy"), allow_pickle=True)
assert len(preds) >= len(test_idx), "run --stage infer first"
_solvers = {}


def get_solver(shape):
    key = tuple(int(v) for v in shape)
    if key not in _solvers:
        shape = np.asarray(key)
        elements, nodes = generate_structured_mesh(dim=shape / shape.max(), nel=shape)
        fk = filter_3D_structured(elements=elements, nodes=nodes, r_min=1.5 / shape.max(),
                                  nelx=shape[0], nely=shape[1], nelz=shape[2])
        _solvers[key] = Solver(mesh=(nodes, elements), filter_kernel=fk, structured=True)
    return _solvers[key]


def evaluate_one(k, move=0.2, pen=3):
    idx = int(test_idx[k])
    shape = shapes[idx]
    ref = np.asarray(topologies[idx], dtype=float).reshape(-1, 1)
    BC, load = np.asarray(BCs[idx], dtype=float), np.asarray(loads[idx], dtype=float)
    vf = float(np.ravel(vfs[idx])[0])
    solver = get_solver(shape)
    solver.material_model = SingleMaterial(E=1, nu=0.33, penalty=pen, volume_fraction=vf, void=1e-9)
    solver.move = move
    solver.reset_BC()
    solver.reset_F()
    solver.add_BCs(BC[:, 0:3], BC[:, 3:6])
    solver.add_Forces(load[:, 0:3], load[:, 3:6])
    pred = np.asarray(preds[k], dtype=float).reshape(-1, 1)
    rho10, rho5, _ = solver.fs_optimize(rho=pred, n_step=10, chk_steps=5)
    fields = (pred, rho5, rho10)                                     # raw, 5 steps, 10 steps
    comps = [float(np.asarray(solver.FEA(rho=(r > 0.5))[1]).ravel()[0]) for r in fields]
    c_ref = float(np.asarray(solver.FEA(rho=ref)[1]).ravel()[0])
    n = int(np.prod(shape))
    return {"k": int(k), "idx": idx, "C_ref": c_ref, "C": comps,
            "CE": [(c - c_ref) / c_ref for c in comps],
            "VFE": [abs(np.sum(r > 0.5) / n - vf) / vf for r in fields]}


ROWS = os.path.join(args.out, "rows.jsonl")
done = {}
if os.path.exists(ROWS):
    for line in open(ROWS):
        r = json.loads(line)
        done[r["k"]] = r
todo = [k for k in range(len(test_idx)) if k not in done]
print(f"{len(done)} problems already solved, {len(todo)} to go", flush=True)


def record(r):
    done[r["k"]] = r
    with open(ROWS, "a") as fh:
        fh.write(json.dumps(r) + "\n")


# One pool per grid shape so each worker builds a single solver (bounded memory).
by_shape = {}
for k in todo:
    by_shape.setdefault(tuple(int(v) for v in shapes[test_idx[k]]), []).append(k)
t0 = time.time()
for shape, ks in by_shape.items():
    print(f"shape {shape}: {len(ks)} problems", flush=True)
    if args.n_jobs > 1:
        with cf.ProcessPoolExecutor(max_workers=min(args.n_jobs, len(ks)),
                                    mp_context=multiprocessing.get_context("fork")) as ex:
            for f in cf.as_completed([ex.submit(evaluate_one, k) for k in ks]):
                record(f.result())
    else:
        for k in ks:
            record(evaluate_one(k))
    print(f"  {len(done)}/{len(test_idx)} solved ({time.time() - t0:.0f} s)", flush=True)

# ------------------------------------------------------------------ summary
CE = np.array([done[k]["CE"] for k in range(len(test_idx))]) * 100
VFE = np.array([done[k]["VFE"] for k in range(len(test_idx))]) * 100
keep = np.all(np.abs(CE) < 1000, axis=1)
lines = [f"NITO-3D reproduction, {len(test_idx)} test problems; outliers (|CE| >= 1000 % at any stage): {(~keep).sum()}",
         "", "Filtered (outliers removed, as in the authors' evaluate.py)",
         f"{'stage':>9} {'CE mean':>9} {'CE med':>9} {'VFE mean':>9} {'VFE med':>9}   | published CE mean/med, VFE mean/med"]
for j, name in enumerate(("raw", "5 steps", "10 steps")):
    p = PUBLISHED[name]
    lines.append(f"{name:>9} {CE[keep, j].mean():9.3f} {np.median(CE[keep, j]):9.3f} {VFE[keep, j].mean():9.3f} "
                 f"{np.median(VFE[keep, j]):9.3f}   | {p[0]} / {p[1]}, {p[2]} / {p[3]}")
lines += ["", "Unfiltered (all problems)", f"{'stage':>9} {'CE mean':>12} {'CE med':>9} {'VFE mean':>9} {'VFE med':>9}"]
for j, name in enumerate(("raw", "5 steps", "10 steps")):
    lines.append(f"{name:>9} {CE[:, j].mean():12.6g} {np.median(CE[:, j]):9.3f} {VFE[:, j].mean():9.3f} {np.median(VFE[:, j]):9.3f}")
open(os.path.join(args.out, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
