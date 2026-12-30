"""Small LoRA for SmolVLM's text layers: train the low-rank update, then add it to the weights."""
import hashlib
from pathlib import Path

import torch
from torch import nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


class LoRALinear(nn.Module):
    """base(x) + scale * B A x, with a frozen base and B = 0 at the start."""

    def __init__(self, base, rank, scale=2.0):
        super().__init__()
        self.base, self.scale = base, scale
        self.a = nn.Parameter(torch.randn(rank, base.in_features, device=base.weight.device) / rank ** .5)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))

    def forward(self, x):
        return self.base(x) + self.scale * ((x @ self.a.to(x.dtype).T) @ self.b.to(x.dtype).T)


def add_lora(model, rank):
    """Freeze the model and wrap the attention projections of its text layers."""
    model.requires_grad_(False)
    names = [name for name, module in model.named_modules()
             if isinstance(module, nn.Linear) and "text_model" in name and name.rsplit(".", 1)[-1] in TARGETS]
    for name in names:
        parent, leaf = name.rsplit(".", 1)
        parent = model.get_submodule(parent)
        setattr(parent, leaf, LoRALinear(getattr(parent, leaf), rank))
    return names


def lora_parameters(model):
    return [p for module in model.modules() if isinstance(module, LoRALinear) for p in (module.a, module.b)]


def adapter_state(model):
    """{layer name: change of its weight matrix, as factors}"""
    return {name: dict(a=m.a.detach().cpu().clone(), b=(m.scale * m.b).detach().cpu().clone())
            for name, m in model.named_modules() if isinstance(m, LoRALinear)}


def adapter_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.no_grad()
def merge_adapter(model, path):
    """Add a saved adapter to the plain model's weights."""
    for name, factors in torch.load(path, map_location="cpu", weights_only=True)["adapter"].items():
        weight = model.get_submodule(name).weight
        change = factors["b"].to(weight.device).float() @ factors["a"].to(weight.device).float()
        weight.copy_((weight.float() + change).to(weight.dtype))
