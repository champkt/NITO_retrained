# Reproducing the NITO-3D table

`reproduce_table2.py` recomputes [`../results/nito3d_reproduction.md`](../results/nito3d_reproduction.md)
with the `nito-trained` model and the authors' ATOMS solver. ATOMS comes from the
`third_party/NITO_Public` submodule.

## 1. Get the NITO-3D dataset

Download the released 3D dataset from the authors' "3D Data" Google Drive folder. The link is in the
[NITO_Public README](https://github.com/ahnobari/NITO_Public). Put these files in one directory:

```
topologies.npy  shapes.npy  loads.npy  vfs.npy  boundary_conditions.npy
```

`topologies.npy` is about 4.3 GB.

## 2. Install the solver dependencies

ATOMS needs scikit-sparse (CHOLMOD) and the plotting packages its `__init__` imports. With conda:

```bash
conda install -c conda-forge scikit-sparse scipy matplotlib pyvista pandas tqdm
```

## 3. Run

```bash
# GPU: raw predictions for the 2,000 held-out problems (under a minute)
python reproduce/reproduce_table2.py --data-dir /path/to/NITO3D_data --out runs/table2 --stage infer

# CPU: ATOMS evaluation and summary (about 1 CPU-minute per problem; resumable)
OMP_NUM_THREADS=1 python reproduce/reproduce_table2.py --data-dir /path/to/NITO3D_data \
    --out runs/table2 --stage solve --n-jobs 32
```

`--stage all` (the default) runs both stages in one environment. `--n 20` gives a quick partial check.

## Outputs

`runs/table2/` will contain:

- `raw_preds.npy`: the raw predictions;
- `rows.jsonl`: per-problem compliances, CE and VFE (stages ordered raw, 5, 10);
- `summary.txt`: the filtered and unfiltered tables, with the published values alongside.

The split is [`../splits/nito3d_split.json`](../splits/nito3d_split.json); see [`../splits/README.md`](../splits/README.md).
