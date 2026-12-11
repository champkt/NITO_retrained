"""Model registry, weight loading and forward passes for the retrained NITO-3D baselines.

The network itself is the authors' `NITO` class, imported unchanged from the pinned
`third_party/NITO_Public` submodule (https://github.com/ahnobari/NITO_Public, commit 48bb051).
"""
import json
import os
import sys

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NITO_PUBLIC = os.path.join(REPO_ROOT, "third_party", "NITO_Public")

# Hugging Face model repository that holds the weights (one sub-folder per model).
# Override with the NITO_HF_REPO environment variable or the `repo_id` argument.
HF_REPO_ID = os.environ.get("NITO_HF_REPO", "champkt/NITO_retrained")

MODELS = {
    "nito-trained": "NITO-3D (22.6M parameters) retrained on the NITO-3D dataset; epoch 50. "
                    "Reproduces Table 2 of Nobari et al. (2024). 'NITO (NITO-trained)' in OAT3D.",
    "oat-trained-23M": "NITO-3D (22.6M parameters) trained on the OAT3D training set; epoch 9 "
                       "(lowest selection-holdout loss). 'NITO (OAT-trained, 23M)' in OAT3D.",
    "oat-trained-811M": "NITO-3D with every width x6 (811M parameters) trained on the OAT3D training set; "
                        "epoch 6 (lowest selection-holdout loss). 'NITO (OAT-trained, 811M)' in OAT3D.",
}


def _nito_classes():
    if not os.path.isfile(os.path.join(NITO_PUBLIC, "NITO", "model.py")):
        raise ImportError(
            f"{NITO_PUBLIC} is empty. Clone with `git clone --recursive`, or run "
            "`git submodule update --init` inside the repository.")
    if NITO_PUBLIC not in sys.path:
        sys.path.insert(0, NITO_PUBLIC)
    from NITO.model import NITO
    from NITO.nn import ConditionalLayerNorm1D
    return NITO, ConditionalLayerNorm1D


def build_network(arch, dim=3):
    """Instantiate the authors' NITO network with the architecture sizes in `arch`."""
    NITO, _ = _nito_classes()
    return NITO(BCs=[dim * 2] * 2,
                BC_n_layers=[arch["BC_n_layers"]] * 2, BC_hidden_size=[arch["BC_hidden_size"]] * 2,
                BC_emb_size=[arch["BC_emb_size"]] * 2,
                Cs=[1, dim], C_n_layers=[arch["C_n_layers"]] * 2, C_hidden_size=[arch["C_hidden_size"]] * 2,
                C_mapping_size=[arch["C_mapping_size"]] * 2,
                Field_n_layers=arch["Field_n_layers"], Field_hidden_size=arch["Field_hidden_size"],
                Fourier_size=arch["Fourier_size"], omega=arch["omega"], freq_scale=arch["freq_scale"],
                input_channels=dim, output_channels=1)


class NITOModel:
    """A loaded network plus the settings it must be run with (see config.json of each model)."""

    def __init__(self, name, net, config, device):
        self.name, self.net, self.config, self.device = name, net, config, torch.device(device)

    @property
    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())

    def __repr__(self):
        return f"NITOModel({self.name!r}, {self.n_params / 1e6:.1f}M parameters, device={self.device})"


def _resolve_files(name, weights_dir, repo_id, revision):
    if weights_dir is not None:
        folder = os.path.join(weights_dir, name)
        return os.path.join(folder, "config.json"), os.path.join(folder, "model.safetensors")
    from huggingface_hub import hf_hub_download
    return tuple(hf_hub_download(repo_id=repo_id, filename=f"{name}/{f}", revision=revision)
                 for f in ("config.json", "model.safetensors"))


def load_model(name, device=None, weights_dir=None, repo_id=HF_REPO_ID, revision=None):
    """Load one of the models in MODELS.

    Weights are downloaded from the Hugging Face repo `repo_id` (cached under ~/.cache/huggingface)
    unless `weights_dir` points at a local copy laid out as <weights_dir>/<name>/{config.json,model.safetensors}.
    """
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    from safetensors.torch import load_file
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg_path, w_path = _resolve_files(name, weights_dir, repo_id, revision)
    with open(cfg_path) as fh:
        config = json.load(fh)
    with torch.device("meta"):            # no random initialisation: every tensor comes from the file
        net = build_network(config["architecture"])
    state = {k: v.float() if v.is_floating_point() else v
             for k, v in load_file(w_path, device=str(device)).items()}
    net.load_state_dict(state, assign=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return NITOModel(name, net, config, device)


def forward_fast(net, inputs):
    """Output-identical to `net(inputs)` for a single topology, but the conditioning modulation is
    computed once instead of once per query point (the authors' forward tiles the condition vector
    to every point, which does not fit in memory for the 811M model)."""
    _, ConditionalLayerNorm1D = _nito_classes()
    coords, mult, BCs, BC_mask, BCs_batch, Cs, bc_size = inputs
    BC_emb = [net.BC_Networks[i](BCs[i], BC_mask[i], bc_size[i], BCs_batch[i]) for i in range(len(BCs))]
    C_emb = [net.C_Networks[i](Cs[i]) for i in range(len(Cs))]
    cond = torch.cat([torch.cat(BC_emb, -1), torch.cat(C_emb, -1)], -1)          # (B, C)
    g = net.gen
    B = cond.shape[0]
    x = g.fourier_feature_mapping(coords, g.B.tile([coords.shape[0], 1, 1]))   # (B*mult, 2F)
    for layer in g.layers:
        if isinstance(layer, ConditionalLayerNorm1D):
            w = layer.c_var_mult(cond)[:, None, :]
            b = layer.c_mean_shift(cond)[:, None, :]
            x = torch.nn.functional.layer_norm(x, [layer.in_dim]).view(B, mult, -1) * w + b
            x = torch.sin(x.reshape(B * mult, -1) * g.omega)
        else:
            x = layer(x)
    return g.output_layer(x)
