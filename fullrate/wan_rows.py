"""Loads Wan 2.2 weights in lightx2v's INT8 form (one scale per output row, safetensors) and runs them on our kernels.
Weights: huggingface.co/lightx2v/Wan2.2-Distill-Models, Apache-2.0."""
import torch
from . import wan_block


class RowLinear(torch.nn.Module):
    """An int8 layer whose scale belongs to each output row. Our multiply runs with block scale 1; wan_block.mul() then applies the row scale."""
    def __init__(s, w, row, bias):
        super().__init__(); n, k = w.shape
        for name, t in (("int8_weight", w), ("row", row.flatten().to(torch.bfloat16)), ("bias", bias.to(torch.bfloat16)), ("scale", torch.ones((n + 127) // 128, (k + 127) // 128))):
            s.register_buffer(name, t.contiguous())

    def forward(s, x):
        from ops.core import int8_quant  # TurboDiffusion
        z = x.reshape(-1, x.shape[-1]).contiguous(); return (wan_block.mul(int8_quant(z), s) + s.bias).view(*x.shape[:-1], -1)


class Settings(torch.nn.Module):
    """What our attention reads: the share of blocks, and an empty linear branch, because these weights were made without one."""
    def __init__(s, share):
        super().__init__(); s.topk = share; s.proj_l = torch.nn.Linear(128, 128, dtype=torch.bfloat16)
        torch.nn.init.zeros_(s.proj_l.weight); torch.nn.init.zeros_(s.proj_l.bias); s.requires_grad_(False)


def load_rows(path, empty_model, share=.1):
    """empty_model: a function that builds TurboDiffusion's Wan2.2-A14B class. Gives the model, running on our kernels."""
    from safetensors import safe_open
    from . import accelerate
    with torch.device("meta"): net = empty_model()
    f = safe_open(path, "pt"); left = set(f.keys())
    def get(n): n = n.replace("._checkpoint_wrapped_module", ""); left.discard(n); return f.get_tensor(n)
    for n, m in list(net.named_modules()):
        if n.startswith("blocks.") and isinstance(m, torch.nn.Linear):
            parent, child = n.rsplit(".", 1); setattr(net.get_submodule(parent), child, RowLinear(get(n + ".weight"), get(n + ".weight_scale"), get(n + ".bias")))
    for n, p in list(net.named_parameters()):
        t = get(n); t = t.flatten(1) if n == "patch_embedding.weight" else t
        if t.shape != p.shape: raise ValueError(f"{n}: {tuple(t.shape)} in the file, {tuple(p.shape)} in the model")
        if n.startswith(("patch_embedding", "text_embedding")) or "cross_attn.norm_k" in n: t = t.to(torch.bfloat16)
        parent, child = n.rsplit(".", 1); setattr(net.get_submodule(parent), child, torch.nn.Parameter(t.contiguous(), requires_grad=False))
    if left: raise ValueError(f"weights nobody asked for: {sorted(left)[:5]}")
    for b in net.blocks: b.self_attn.attn_op.local_attn = Settings(share)
    return accelerate(net).eval()
