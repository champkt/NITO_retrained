"""Write a small example problem: a 64 x 32 x 16 cantilever, clamped on the x = 0 face, with a
downward point load at the centre of the free end. Output: examples/cantilever.npz

  python examples/make_cantilever.py
  python predict.py --model nito-trained --input examples/cantilever.npz
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nito_retrained import Problem  # noqa: E402

nx, ny, nz = 64, 32, 16
j, k = np.meshgrid(np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
clamped = np.stack([np.zeros(j.size), j.ravel(), k.ravel(), np.ones(j.size), np.ones(j.size), np.ones(j.size)], 1)
load = np.array([[nx, ny // 2, nz // 2, 0.0, -1.0, 0.0]])

problem = Problem(shape=(nx, ny, nz), vf=0.3, supports=clamped, loads=load)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cantilever.npz")
problem.save(out)
print(f"wrote {out}: {nx}x{ny}x{nz} elements, {len(clamped)} support nodes, 1 load node, vf 0.3")
