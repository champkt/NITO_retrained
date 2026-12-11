# NITO-3D reproduction: retrained model vs. published results

Model: `nito-trained` (22,560,929 parameters, epoch 50), trained from random initialization on the
released NITO-3D dataset with 2,000 problems held out (`splits/nito3d_split.json`).
Published values are from Table 2 of Nobari, Regenwetter & Ahmed (2024).

## Protocol

The evaluation is a 3D port of the authors' public `evaluate.py` (NITO_Public) and uses their ATOMS
finite-element solver:

- **Raw:** the predicted field is binarized at ρ > 0.5. Its compliance is compared with the compliance of
  the dataset topology, evaluated by the same solver.
- **5 / 10 steps:** the raw field initializes the authors' direct SIMP optimization. Results are recorded
  after 5 and 10 steps and binarized at ρ > 0.5.
- **Settings:** E = 1, ν = 0.33, SIMP penalty 3, void modulus 1e-9, move limit 0.2, filter radius
  1.5 elements.
- **Compliance error:** CE = 100 (C_pred − C_ref) / C_ref.
- **Volume-fraction error:** VFE = 100 |v_pred − v*| / v*. This is the absolute relative error, as in
  the original paper.
- **Outliers:** the public script drops a problem from every stage if |CE| ≥ 1000 % at any stage. This
  removes 77 of the 2,000 problems (3.9 %), leaving 1,923.

Our test split was generated independently: `numpy.random.default_rng(20260910)`, first 2,000 of a
permutation of the 106,425 problems. It is not asserted to match the split used for the published
results.

## Filtered (public-script outlier rule, 1,923 problems)

All values are percentages; lower is better.

| Stage    | Source    | CE mean | CE median | VFE mean | VFE median |
|----------|-----------|--------:|----------:|---------:|-----------:|
| Raw      | Published |   5.95  |   0.32    |   4.38   |   2.40     |
| Raw      | Retrained |   6.552 |   0.414   |   4.393  |   2.755    |
| 5 steps  | Published |   0.52  |   0.11    |   0.96   |   0.81     |
| 5 steps  | Retrained |   0.267 |   0.111   |   0.939  |   0.795    |
| 10 steps | Published |   0.31  |   0.077   |   0.67   |   0.54     |
| 10 steps | Retrained |   0.150 |   0.071   |   0.608  |   0.532    |

## Unfiltered (all 2,000 problems)

| Stage    | CE mean           | CE median | VFE mean | VFE median |
|----------|------------------:|----------:|---------:|-----------:|
| Raw      | 2.862447 × 10⁸    |   0.461   |   4.642  |   2.830    |
| 5 steps  | 0.311             |   0.118   |   0.970  |   0.804    |
| 10 steps | 0.175             |   0.074   |   0.628  |   0.543    |

The very large unfiltered raw CE mean comes from a small number of near-singular binarized raw fields.
These are the large compliance errors the outlier rule is meant to remove; the NITO-3D paper attributes
them to missed loads.

## Summary

- **After 5 or 10 optimization steps,** the retrained model matches or beats the published numbers.
- **Raw predictions** are slightly worse: CE median 0.41 % vs. 0.32 %.
- **Speed:** inference takes 12.7 ms per topology on one H100 GPU. The 10-step direct optimization takes
  66 s per topology on one CPU core (CHOLMOD).

## Training recipe (not included in this repository)

- **Schedule:** 50 epochs, batch size 32, 2,048 sampled points per topology.
- **Optimizer:** AdamW with weight decay 1e-4; cosine learning rate from 1e-4 to 1e-5, stepped once per
  epoch.
- **Precision and seed:** float16 mixed precision; seed 0.
- **Architecture sizes:** the paper does not state them. We took them from the authors' public 2D
  configuration (`run_train_experiments.sh`):
  - BC encoders: 4 layers, width 256, embedding 80;
  - global-condition encoders: 4 layers, width 256;
  - coordinate field: 8 layers, width 1024;
  - Fourier features: size 512, frequency scale 10, ω = 1.
  
  Coordinates and shape are normalized by the largest grid dimension. These sizes are our
  reconstruction, not verified original 3D hyperparameters.

To recompute these tables, see [`../reproduce/README.md`](../reproduce/README.md).
