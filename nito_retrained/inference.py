"""Full-grid inference: one density per element, returned as a float32 array of shape (nx, ny, nz)."""
import numpy as np
import torch

from .models import forward_fast
from .problem import conditioning

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


@torch.no_grad()
def predict_rows(model, bc_rows, load_rows, vf, shape, chunk=262144):
    """Low-level call on conditioning rows that are already normalised (see problem.conditioning).

    Query points are the element indices (i, j, k) / max(shape), enumerated in C order over (x, y, z),
    exactly as in the authors' NITO_Dataset. Points are processed in chunks of `chunk`; the result
    does not depend on the chunk size.
    """
    dev, cfg, net = model.device, model.config, model.net
    shape = np.asarray(shape, dtype=np.int64).ravel()
    nx, ny, nz = (int(v) for v in shape)
    bc_rows = np.asarray(bc_rows, dtype=np.float32).reshape(-1, 6)
    load_rows = np.asarray(load_rows, dtype=np.float32).reshape(-1, 6)
    BCs = [torch.from_numpy(bc_rows).to(dev), torch.from_numpy(load_rows).to(dev)]
    BCs_batch = [torch.zeros(len(bc_rows), dtype=torch.long, device=dev),
                 torch.zeros(len(load_rows), dtype=torch.long, device=dev)]
    Cs = [torch.tensor([[float(vf)]], dtype=torch.float32, device=dev),
          torch.tensor((shape / shape.max())[None, :], dtype=torch.float32, device=dev)]
    bc_size = [len(bc_rows), len(load_rows)]

    grid = np.indices((nx, ny, nz)).reshape(3, -1).T.astype(np.float32) / float(shape.max())
    out = np.empty(grid.shape[0], dtype=np.float32)
    # Mixed precision as used for the reported results (GPU only; CPU runs in float32).
    use_amp = dev.type == "cuda"
    amp_dtype = _DTYPES[cfg["autocast_dtype"]]
    for s in range(0, grid.shape[0], chunk):
        coords = torch.from_numpy(grid[s:s + chunk]).to(dev)
        inputs = [coords, coords.shape[0], BCs, [None, None], BCs_batch, Cs, bc_size]
        with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            logits = forward_fast(net, inputs) if cfg["forward"] == "fast" else net(inputs)
            p = torch.sigmoid(logits).reshape(-1)
        out[s:s + chunk] = p.float().cpu().numpy()
    return out.reshape((nx, ny, nz), order="C")


def predict(model, problem, chunk=262144):
    """Predict the density field of a Problem. Returns float32 (nx, ny, nz) densities in [0, 1]."""
    c = conditioning(problem, model.config["load_scale"])
    return predict_rows(model, c["bc"], c["load"], c["vf"], c["shape"], chunk=chunk)
