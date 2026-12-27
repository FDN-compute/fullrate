"""Wan2.2 transformer block with every step on our kernels: one quantised input shared by q, k and v, our own attention,
and norms, adds and gelu merged with the int8 rounding that follows them. Batch size 1, no context parallel."""
import torch
from . import fdn_gemm, fdn_ops, fdn_small as S, wan_attn
_rope = [None, None, None]
def cos_sin(freqs, L, hd):
    if _rope[0] is not freqs:
        f = freqs.view(L, hd // 2).float(); _rope[:] = [freqs, f.cos().contiguous(), f.sin().contiguous()]
    return _rope[1], _rope[2]
def mul(q, lin):
    m = q[0].shape[0]; y = torch.empty(m, lin.int8_weight.shape[0], dtype=torch.bfloat16, device=q[0].device)
    fdn_gemm.fdn_gemm(q[0], q[1], lin.int8_weight, lin.scale, y, 192, 192, 8 if m > 50000 else 16)
    row = getattr(lin, "row", None); return y if row is None else y.mul_(row)  # weights with one scale per row, see wan_rows.py
def block_forward(self, x, e, seq_lens, freqs, context, context_lens):
    assert x.shape[0] == 1 and x.dtype == torch.bfloat16
    e = (self.modulation + e)[0].float(); x = x[0].contiguous(); L, C = x.shape
    a, c = self.self_attn, self.cross_attn; n, d = a.num_heads, a.head_dim; cs, sn = cos_sin(freqs, L, d); R = fdn_ops.row_norm
    st = S.row_stats(x, self.norm1.eps); Q = S.norm_quant(x, st, 1 + e[1], e[0].contiguous())
    q = mul(Q, a.q); R(q, q, "rms", s=a.norm_q.weight.float(), bias=a.q.bias, cos=cs, sin=sn, eps=a.norm_q.eps)
    k = mul(Q, a.k); R(k, k, "rms", s=a.norm_k.weight.float(), bias=a.k.bias, cos=cs, sin=sn, eps=a.norm_k.eps)
    v = mul(Q, a.v); del Q
    y = wan_attn.attention(a.attn_op.local_attn, q.view(L, n, d), k.view(L, n, d), v.view(L, n, d), 4 if L > 50000 else 1, a.v.bias); del q, k, v
    y = mul(y, a.o); st = S.add_stats(x, y, a.o.bias, e[2].contiguous(), self.norm3.eps); del y
    q = mul(S.norm_quant(x, st, self.norm3.weight.float(), self.norm3.bias.float()), c.q); R(q, q, "rms", s=c.norm_q.weight.float(), bias=c.q.bias, eps=c.norm_q.eps)
    k = c.norm_k(c.k(context)).view(-1, n, d).contiguous(); v = c.v(context).view(-1, n, d).contiguous()
    y = wan_attn.cross(q.view(L, n, d), k, v); del q
    y = mul(y, c.o); st = S.add_stats(x, y, c.o.bias, None, self.norm2.eps); del y
    y = mul(S.norm_quant(x, st, 1 + e[4], e[3].contiguous()), self.ffn[0]); y = S.act_quant(y, self.ffn[0].bias, True)
    y = mul(y, self.ffn[2]); fdn_ops.elem("add", y, self.ffn[2].bias, x=x, e=e[5].contiguous())
    return x[None]
