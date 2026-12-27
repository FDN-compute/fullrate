"""Fullrate: CUDA kernels that make Wan video models faster on an RTX 3090.

    import fullrate as fr
    fr.accelerate(model)            # INT8 Wan transformer from TurboDiffusion
    vae = fr.FastVAE(vae)           # same encode() and decode()
    model = fr.Pinned(model)        # "with model as m:" puts it on the card, and takes it off after

Check an install with:  python -m fullrate
"""
import types
import torch
from . import fdn_attn, fdn_conv, fdn_gemm, fdn_ops, fdn_small, fdn_vae
from .pinned import Pinned
from .wan_vae import FastVAE
from .wan_vae_bf16 import FastVAE as OldFastVAE
from .ahead import Ahead
from .saver import Saver
from .wan_rows import load_rows
__version__ = "0.1.0"
__all__ = ["accelerate", "load_rows", "set_attention", "forget", "int8_matmul", "Pinned", "Ahead", "FastVAE", "OldFastVAE", "Saver", "fdn_attn", "fdn_conv", "fdn_gemm", "fdn_ops", "fdn_small", "fdn_vae"]


def int8_matmul(a, a_scale, b, b_scale):
    """a [m,k] times b [n,k] turned on its side, both int8 with one float scale per 128x128 block. Gives bf16 [m,n]."""
    out = torch.empty(a.shape[0], b.shape[0], dtype=torch.bfloat16, device=a.device)
    fdn_gemm.fdn_gemm(a, a_scale, b, b_scale, out, 192, 192, 8 if a.shape[0] > 50000 else 16)
    return out


def _blocks(model):
    found = [m for m in model.modules() if type(m).__name__ == "WanAttentionBlock"]
    if not found:
        raise TypeError("No Wan transformer blocks found in this model")
    return found


def accelerate(model, version=2):
    """Runs every Wan block of this model on our kernels. Changes the model in place. Weights stay as they are.
    version 2: our own attention too. version 1: attention stays on SpargeAttn. Can be called again to switch."""
    from . import wan_block, wan_block_v1
    run = {1: wan_block_v1, 2: wan_block}[version].block_forward
    blocks = _blocks(model)
    for b in blocks:
        if not hasattr(b.ffn[0], "int8_weight"):
            raise TypeError("The model must use TurboDiffusion's INT8 layers (quant_linear=True)")
    for b in blocks:
        b.forward = types.MethodType(run, b)
    return model


def forget():
    """Frees the small position table kept between steps. Call it when a video is done or its size changes."""
    from . import wan_block, wan_block_v1
    wan_block._rope[:] = [None] * 3
    wan_block_v1._rope[:] = [None] * 3


def set_attention(model, share):
    """How much of the video each spot looks at: 0.1 is the makers' setting. Higher looks cleaner and is slower."""
    if not 0 < share <= 1:
        raise ValueError("share must be above 0 and at most 1")
    for b in _blocks(model):
        b.self_attn.attn_op.local_attn.topk = share
    return model
