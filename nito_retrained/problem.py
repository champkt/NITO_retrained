"""Problem definition and conversion to NITO conditioning.

A problem is a structured hexahedral grid of nx x ny x nz elements, i.e. (nx+1) x (ny+1) x (nz+1)
nodes, with integer node coordinates (i, j, k), 0 <= i <= nx, etc.

  shape     (3,)   number of elements per axis (nx, ny, nz)
  vf        float  prescribed volume fraction
  supports  (K, 6) node coordinates (i, j, k) + fixity flags (fx, fy, fz) in {0, 1}
  loads     (L, 6) node coordinates (i, j, k) + force vector (Fx, Fy, Fz)

NITO conditioning (the same for every model here):
  * node coordinates are divided by max(shape);
  * duplicate support nodes are merged (union of fixed DOFs); rows with no fixed DOF are dropped;
  * load rows with a zero force vector are dropped; the remaining force vectors are scaled by the
    model's `load_scale` rule: "unit" (each vector to unit norm; nito-trained, whose training data
    has unit point loads) or "max" (all vectors divided by the largest norm; oat-trained models);
  * global conditions are [vf] and shape / max(shape).
"""
import os
from dataclasses import dataclass

import numpy as np


@dataclass
class Problem:
    shape: np.ndarray
    vf: float
    supports: np.ndarray
    loads: np.ndarray

    def __post_init__(self):
        self.shape = np.asarray(self.shape, dtype=np.int64).ravel()
        self.vf = float(np.ravel(self.vf)[0])
        self.supports = np.asarray(self.supports, dtype=np.float64).reshape(-1, 6)
        self.loads = np.asarray(self.loads, dtype=np.float64).reshape(-1, 6)
        if self.shape.shape != (3,) or (self.shape < 1).any():
            raise ValueError(f"shape must be three positive element counts, got {self.shape.tolist()}")
        if not 0.0 < self.vf < 1.0:
            raise ValueError(f"vf must be in (0, 1), got {self.vf}")
        for name, rows in (("supports", self.supports), ("loads", self.loads)):
            if len(rows) == 0:
                raise ValueError(f"problem has no {name}")
            pos = rows[:, :3]
            if (pos < 0).any() or (pos > self.shape[None, :]).any() or not np.allclose(pos, np.rint(pos)):
                raise ValueError(f"{name}: node coordinates must be integers in [0, n] per axis")

    @classmethod
    def from_npz(cls, path):
        """Read a problem from .npz. Two key layouts are accepted:
        this package's  {shape, vf, supports, loads}, or
        OAT3D logs      {dims, vf, bcs, bc_c, loads, load_v} (node coordinates + per-node flags/vectors)."""
        d = np.load(path, allow_pickle=False)
        keys = set(d.files)
        if {"shape", "vf", "supports", "loads"} <= keys:
            return cls(d["shape"], d["vf"], d["supports"], d["loads"])
        if {"dims", "vf", "bcs", "bc_c", "loads", "load_v"} <= keys:
            return cls(d["dims"], d["vf"],
                       np.concatenate([np.asarray(d["bcs"]).reshape(-1, 3), np.asarray(d["bc_c"]).reshape(-1, 3)], 1),
                       np.concatenate([np.asarray(d["loads"]).reshape(-1, 3), np.asarray(d["load_v"]).reshape(-1, 3)], 1))
        raise KeyError(f"{os.path.basename(path)}: expected keys (shape, vf, supports, loads) or "
                       f"(dims, vf, bcs, bc_c, loads, load_v); found {sorted(keys)}")

    def save(self, path):
        np.savez(path, shape=self.shape, vf=np.float64(self.vf), supports=self.supports, loads=self.loads)


def conditioning(problem, load_scale):
    """Problem -> NITO conditioning rows: support rows (K', 6), load rows (L', 6), vf, shape."""
    shape = problem.shape
    scale = float(shape.max())

    loads = problem.loads[:, :3]
    load_v = problem.loads[:, 3:]
    norms = np.linalg.norm(load_v, axis=1)
    keep = norms > 1e-12
    if not keep.any():
        raise ValueError("all load vectors are zero")
    loads, load_v, norms = loads[keep], load_v[keep], norms[keep]
    if load_scale == "unit":
        load_v = load_v / norms[:, None]
    elif load_scale == "max":
        load_v = load_v / norms.max()
    elif load_scale != "none":
        raise ValueError("load_scale must be 'unit', 'max' or 'none'")

    nodes = np.rint(problem.supports[:, :3]).astype(np.int64)
    flags = np.rint(problem.supports[:, 3:]).astype(np.int64)
    uniq, inv = np.unique(nodes, axis=0, return_inverse=True)
    merged = np.zeros((len(uniq), 3), dtype=np.int64)
    np.maximum.at(merged, inv.ravel(), flags)
    fixed = merged.any(axis=1)
    if not fixed.any():
        raise ValueError("no support row fixes any degree of freedom")
    uniq, merged = uniq[fixed], merged[fixed]

    return {"bc": np.concatenate([uniq / scale, merged.astype(np.float64)], 1),
            "load": np.concatenate([loads / scale, load_v], 1),
            "vf": problem.vf,
            "shape": shape}
