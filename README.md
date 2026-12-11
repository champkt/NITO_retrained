# NITO_retrained: retrained NITO-3D baselines for OAT3D

This repository has the **inference code and model weights for the NITO-3D baselines evaluated in
OAT3D**. NITO-3D (Nobari, Regenwetter & Ahmed, 2024) is a neural-implicit-field model for 3D topology
optimization. No 3D checkpoint was released, so we retrained it:

- on the original NITO-3D dataset, to reproduce the paper's results;
- on the OAT3D training set, at two model sizes.

The network is the authors' `NITO` class. It is used unchanged from their public code
([ahnobari/NITO_Public](https://github.com/ahnobari/NITO_Public)), which is included as a git submodule
pinned to commit `48bb051`. This repository adds:

- weight loading;
- conversion of a 3D problem into NITO's conditioning;
- full-grid inference;
- an optional script that recomputes the reproduction table.

Training code is not included.

## Models

The weights are hosted on Hugging Face at
[`champkt/NITO_retrained`](https://huggingface.co/champkt/NITO_retrained). They are downloaded
automatically on first use.

| Model name         | Parameters | Training data                         | Checkpoint                         | Name in OAT3D            |
|--------------------|-----------:|---------------------------------------|------------------------------------|--------------------------|
| `nito-trained`     | 22.6 M     | NITO-3D dataset (2,000 problems held out) | epoch 50 (final)               | NITO (NITO-trained)      |
| `oat-trained-23M`  | 22.6 M     | OAT3D training set                    | epoch 9 (best selection holdout)   | NITO (OAT-trained, 23M)  |
| `oat-trained-811M` | 811 M      | OAT3D training set                    | epoch 6 (best selection holdout)   | NITO (OAT-trained, 811M) |

`oat-trained-811M` is the same architecture with every width multiplied by 6 and the same depth.

For both OAT-trained models, the checkpoint was chosen by cross-entropy on 2,000 training-set problems
that were never trained on. The OAT3D test set was not used to choose checkpoints. Each model's
`config.json` on Hugging Face records its training recipe.

[`splits/nito3d_split.json`](splits/nito3d_split.json) gives the exact train and test rows of the
NITO-3D dataset used for `nito-trained`. [`splits/README.md`](splits/README.md) describes it and the
OAT3D splits.

## Installation

```bash
git clone --recursive https://github.com/champkt/NITO_retrained.git
cd NITO_retrained
# if you cloned without --recursive:
git submodule update --init

pip install -r requirements.txt
```

- **PyTorch:** install a CUDA build first, following [pytorch.org](https://pytorch.org/get-started/locally/).
  We tested with Python 3.10, PyTorch 2.9 (CUDA 12.8) and NumPy 2.2.
- **GPU:** recommended, though the code also runs on CPU.
- **Memory:** `oat-trained-811M` needs about 3.3 GB for its float32 weights, plus activations. Lower
  `--chunk` if you run out of GPU memory.

## Running inference

### 1. Try the example

```bash
python examples/make_cantilever.py            # writes examples/cantilever.npz
python predict.py --model nito-trained --input examples/cantilever.npz --out predictions/
```

The example is a 64×32×16 cantilever, clamped at x = 0, with a point load at the free end and a
volume fraction of 0.3.

Other useful commands:

```bash
python predict.py --list                       # list the models
python predict.py --model oat-trained-811M --input problems/*.npz --out predictions/ --device cuda:0
```

The first run downloads the weights to `~/.cache/huggingface`. To use weights you downloaded yourself,
pass `--weights-dir DIR`, where DIR is laid out as `DIR/<model>/{config.json,model.safetensors}`.

### 2. Output

There is one file per input, `predictions/<input name>.npz`, containing:

| key       | content                                                                           |
|-----------|-----------------------------------------------------------------------------------|
| `density` | float32 `(nx, ny, nz)`: predicted element densities in [0, 1], one per element    |
| `shape`, `vf`, `model` | copied from the input and the command line, for reference            |

`density` is the raw model output: it is not binarized, thresholded or post-optimized. The OAT3D
baseline results use these raw fields.

### 3. Input format

One problem per `.npz` file, on a structured grid of `nx × ny × nz` unit hexahedral elements.
The grid has `(nx+1) × (ny+1) × (nz+1)` nodes, and nodes are addressed by integer coordinates
`(i, j, k)` with `0 ≤ i ≤ nx` (likewise for j and k).

| key        | shape    | content                                                           |
|------------|----------|-------------------------------------------------------------------|
| `shape`    | `(3,)`   | number of elements `(nx, ny, nz)`                                 |
| `vf`       | scalar   | prescribed volume fraction, in (0, 1)                             |
| `supports` | `(K, 6)` | `i, j, k, fx, fy, fz`: node coordinates and fixity flags (1 = fixed) |
| `loads`    | `(L, 6)` | `i, j, k, Fx, Fy, Fz`: node coordinates and force vector          |

OAT3D problem files (`*_logs.npz`, with keys `dims, vf, bcs, bc_c, loads, load_v`) are also accepted
as they are.

### 4. Python API

```python
from nito_retrained import Problem, load_model, predict

model = load_model("oat-trained-23M")              # or "nito-trained", "oat-trained-811M"
problem = Problem(shape=(64, 32, 16), vf=0.3,
                  supports=[[0, j, k, 1, 1, 1] for j in range(33) for k in range(17)],
                  loads=[[64, 16, 8, 0.0, -1.0, 0.0]])
density = predict(model, problem)                   # float32 array, shape (64, 32, 16)
```

`predict_rows(model, bc_rows, load_rows, vf, shape)` takes conditioning rows that are already in
NITO's normalized layout, for example the rows of the NITO-3D dataset.

### How a problem is converted to model conditioning

`nito_retrained/problem.py` applies the same rules for every model:

- **Node coordinates:** divided by `max(nx, ny, nz)`.
- **Query points:** the element indices `(i, j, k) / max(nx, ny, nz)`, enumerated in C order over
  (x, y, z). This is the same as the authors' data loader.
- **Supports:** duplicate support nodes are merged, taking the union of fixed DOFs. Nodes with no
  fixed DOF are dropped.
- **Loads:** zero-force load rows are dropped. Force vectors are then scaled in one of two ways:
  - `nito-trained`: each vector is scaled to unit norm, matching the NITO-3D data, which has unit point
    loads. When distinct loaded nodes carry unequal forces, this discards their relative magnitudes.
  - `oat-trained-*`: all vectors are divided by the largest force norm in the problem, which keeps
    relative magnitudes.
- **Global conditions:** `[vf]` and `shape / max(shape)`.

### Numerical precision

On GPU, inference runs in mixed precision, which is how the reported results were produced:
float16 for `nito-trained` and bfloat16 for the OAT-trained models. On CPU it runs in float32, so
outputs differ slightly from GPU outputs.

Different GPU types can also differ at the level of half-precision rounding. Between an H100 and an
L40S, the largest per-voxel difference we saw was 0.008 (mean 0.0004).

On one H100, this code reproduces the predictions behind the OAT3D and reproduction tables exactly:

- `nito-trained`, `oat-trained-811M`: bit for bit;
- `oat-trained-23M`: within the bound above, because its reported fields were generated on an L40S.

## Reproduction of the NITO-3D paper

We compared `nito-trained` with Table 2 of the NITO-3D paper on our 2,000-problem held-out split,
using the authors' evaluation protocol and ATOMS solver. All values are percentages; the table applies
the public script's outlier rule, which leaves 1,923 of 2,000 problems.

| Stage    | Source    | CE mean | CE median | VFE mean | VFE median |
|----------|-----------|--------:|----------:|---------:|-----------:|
| Raw      | Published |   5.95  |   0.32    |   4.38   |   2.40     |
| Raw      | Retrained |   6.552 |   0.414   |   4.393  |   2.755    |
| 5 steps  | Published |   0.52  |   0.11    |   0.96   |   0.81     |
| 5 steps  | Retrained |   0.267 |   0.111   |   0.939  |   0.795    |
| 10 steps | Published |   0.31  |   0.077   |   0.67   |   0.54     |
| 10 steps | Retrained |   0.150 |   0.071   |   0.608  |   0.532    |

After 5 or 10 optimization steps, the retrained model matches or beats the published results. Its raw
predictions are slightly worse.

[`results/nito3d_reproduction.md`](results/nito3d_reproduction.md) has:

- the full protocol;
- the unfiltered table (all 2,000 problems);
- the training recipe.

[`reproduce/`](reproduce/README.md) has the script and instructions to recompute both tables from the
released NITO-3D dataset.

## Repository layout

```
nito_retrained/        package: models.py (registry, weight loading), problem.py (input -> conditioning),
                       inference.py (full-grid prediction)
predict.py             command-line inference
examples/              make_cantilever.py: writes a small example problem
splits/                nito3d_split.json: train/test row indices into the NITO-3D dataset
reproduce/             reproduce_table2.py and instructions
results/               reproduction tables
third_party/NITO_Public  git submodule: the authors' code (NITO network; ATOMS solver for reproduce/)
```

## Citation

If you use these models, please cite the NITO-3D and NITO papers:

```bibtex
@inproceedings{nobari2024nito3d,
  author    = {Nobari, Amin Heyrani and Regenwetter, Lyle and Ahmed, Faez},
  title     = {Towards Domain-Adaptive, Resolution-Free {3D} Topology Optimization With Neural Implicit Fields},
  booktitle = {ASME International Design Engineering Technical Conferences and Computers and Information in Engineering Conference},
  year      = {2024},
  doi       = {10.1115/DETC2024-142135}
}

@article{nobari2025nito,
  author  = {Nobari, Amin Heyrani and Regenwetter, Lyle and Giannone, Giorgio and Ahmed, Faez},
  title   = {{NITO}: Neural Implicit Fields for Resolution-Free and Domain-Adaptable Topology Optimization},
  journal = {Transactions on Machine Learning Research},
  year    = {2025},
  note    = {arXiv:2402.05073}
}
```

These models are the NITO baselines of OAT3D. Please also cite OAT3D:

```bibtex
@misc{chen2026oat3d,
  author = {Chen, Hongrui and Thiamchaiboonthawee, Kittipong and Wei, Zhen and Nobari, Amin Heyrani and Ahmed, Faez},
  title  = {{OAT3D}: A Generative Model for {3D} Shape- and Resolution-Free Structural Topology Optimization},
  year   = {2026},
  eprint = {2611.29253},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```

## License

The code in this repository (`nito_retrained/`, `predict.py`, `examples/`, `reproduce/`) and the model
weights are released under the [MIT License](LICENSE).

`third_party/NITO_Public` is not part of this repository. It is a reference to the authors' repository,
which is subject to its own terms; at the pinned commit it has no license file.
