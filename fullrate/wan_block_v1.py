"""The first version of our block, with SpargeAttn for attention. Wan2.2 transformer block on our two kernels: shares one quantised input between q, k and v,
and does norm / scale / bias / rotate / add in single passes. Batch size 1, no context parallel."""
import torch
from . import fdn_gemm, fdn_ops
from ops.core import int8_quant
_rope = [None, None, None]
def cos_sin(freqs, L, hd):
    if _rope[0] is not freqs:
        f = freqs.view(L, hd // 2).float(); _rope[:] = [freqs, f.cos().contiguous(), f.sin().contiguous()]
    return _rope[1], _rope[2]
def mul(q, lin):
    m = q[0].shape[0]; y = torch.empty(m, lin.int8_weight.shape[0], dtype=torch.bfloat16, device=q[0].device)
    fdn_gemm.fdn_gemm(q[0], q[1], lin.int8_weight, lin.scale, y, 192, 192, 8 if m > 50000 else 16); return y
def heads(attn, q, k, v, parts):
    """Self-attention a few heads at a time: heads don't depend on each other, so the maths is the same and the peak memory is lower"""
    if parts == 1: return attn(q, k, v)
    n = q.shape[2]; out = torch.empty_like(q)
    for h in torch.arange(n).chunk(parts): s = slice(int(h[0]), int(h[-1]) + 1); out[:, :, s] = attn(q[:, :, s], k[:, :, s], v[:, :, s])
    return out
def block_forward(self, x, e, seq_lens, freqs, context, context_lens):
    assert x.shape[0] == 1 and x.dtype == torch.bfloat16
    e = (self.modulation + e)[0].float(); x = x[0].contiguous(); L, C = x.shape
    a, c = self.self_attn, self.cross_attn; n, d = a.num_heads, a.head_dim; cs, sn = cos_sin(freqs, L, d); R, E = fdn_ops.row_norm, fdn_ops.elem
    h = torch.empty_like(x)
    R(x, h, "layer", s=1 + e[1], b=e[0].contiguous(), eps=self.norm1.eps); Q = int8_quant(h); del h
    q = mul(Q, a.q); R(q, q, "rms", s=a.norm_q.weight.float(), bias=a.q.bias, cos=cs, sin=sn, eps=a.norm_q.eps)
    k = mul(Q, a.k); R(k, k, "rms", s=a.norm_k.weight.float(), bias=a.k.bias, cos=cs, sin=sn, eps=a.norm_k.eps)
    v = mul(Q, a.v); E("bias", v, a.v.bias); del Q
    y = heads(a.attn_op.local_attn, q.view(1, L, n, d), k.view(1, L, n, d), v.view(1, L, n, d), 4 if L > 50000 else 1).flatten(2)[0].contiguous(); del q, k, v
    y = mul(int8_quant(y), a.o); E("add", y, a.o.bias, x=x, e=e[2].contiguous())
    h = torch.empty_like(x)
    R(x, h, "layer", s=self.norm3.weight.float(), b=self.norm3.bias.float(), eps=self.norm3.eps)
    q = mul(int8_quant(h), c.q); R(q, q, "rms", s=c.norm_q.weight.float(), bias=c.q.bias, eps=c.norm_q.eps)
    k = c.norm_k(c.k(context)).view(1, -1, n, d); v = c.v(context).view(1, -1, n, d)
    y = c.attn_op(q.view(1, L, n, d), k, v).flatten(2)[0].contiguous(); del q
    y = mul(int8_quant(y), c.o); E("add", y, c.o.bias, x=x)
    R(x, h, "layer", s=1 + e[4], b=e[3].contiguous(), eps=self.norm2.eps)
    y = mul(int8_quant(h), self.ffn[0]); E("gelu", y, self.ffn[0].bias)
    y = mul(int8_quant(y), self.ffn[2]); E("add", y, self.ffn[2].bias, x=x, e=e[5].contiguous())
    return x[None]
