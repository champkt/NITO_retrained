# Data splits

## `nito3d_split.json`: NITO-3D dataset (`nito-trained`)

This file holds the train/test split of the released NITO-3D dataset (106,425 problems) used for
`nito-trained`:

- the model was trained on the 104,425 `train_indices`;
- it was evaluated on the 2,000 `test_indices`. These are the rows behind
  [`../results/nito3d_reproduction.md`](../results/nito3d_reproduction.md).

Each index is a row of the dataset arrays from the authors' "3D Data" download: `topologies.npy`,
`shapes.npy`, `loads.npy`, `vfs.npy` and `boundary_conditions.npy`. The two lists are sorted and
disjoint, and together they cover every row exactly once.

The split can be regenerated:

```python
import numpy as np
perm = np.random.default_rng(20260910).permutation(106425)
test, train = np.sort(perm[:2000]), np.sort(perm[2000:])
```

Rows per grid shape:

| Shape (elements) | Train  | Test |
|------------------|-------:|-----:|
| 32×32×32         | 16,834 | 316  |
| 40×40×20         | 16,463 | 294  |
| 60×40×20         | 15,851 | 301  |
| 64×32×16         | 15,242 | 296  |
| 80×40×15         | 14,520 | 286  |
| 120×20×20        | 12,927 | 262  |
| 120×40×10        | 12,588 | 245  |

This split was generated independently. It is not asserted to match the split used for the published
NITO-3D results.

Example: load the held-out problems.

```python
import json, numpy as np
split = json.load(open("splits/nito3d_split.json"))
shapes = np.load("NITO3D_data/shapes.npy", allow_pickle=True)
test_shapes = shapes[split["test_indices"]]
```

## OAT3D dataset (`oat-trained-23M`, `oat-trained-811M`)

The OAT-trained models used the OAT3D dataset splits:

- **Test set:** the first 5,000 problems of the OAT3D dataset manifest. The OAT3D benchmark evaluates
  the first 2,000 of these.
- **Training set:** the remaining 496,865 problems.
- **Checkpoint selection:** 2,000 training problems were held out and never trained on. Selection
  used cross-entropy on these problems.
