"""Self and cross attention for Wan 2.2 on our own kernels. The method, chosen blocks plus a linear branch, is SLA (Apache-2.0)."""
import torch
from . import fdn_attn as F


def attention(sla, q, k, v, groups=4, v_bias=None):
    """q, k, v: bf16 [L, H, 128]. `sla` is the SLA module (its topk and proj_l are used).
    Gives (int8 [L, H * 128], scales), the form the next int8 layer reads. Heads run in `groups` to keep memory low."""
    L, H, D = q.shape; n = -(-H // groups)
    y = torch.empty_like(q, dtype=torch.int8); sc = torch.empty((L + 127) // 128, H, device=q.device)
    W, b = sla.proj_l.weight.float(), sla.proj_l.bias.float().contiguous()
    for h in range(0, H, n):
        m = min(n, H - h); _, kv, km, ks, rms = F.k_side(k, v, h, m, 8, v_bias, False); rms = rms.contiguous()
        qi, qs, qp = F.quant(q, h, m, 128, None); ki, kc, kp = F.quant(k, h, m, 64, km.contiguous())
        s = qp @ kp.mT; K = s.shape[-1]
        lut, cnt = F.make_lut(torch.topk(s, max(1, min(K, int(sla.topk * K))), -1, sorted=False).indices, K); del s
        vi, vs = F.v_int8(v, rms, h, m, v_bias); o = F.sparse8(qi, ki, vi, lut, cnt, qs, kc, vs, rms); del vi, qi, ki
        F.finish(q, o, (W @ kv.mT).to(q.dtype).contiguous(), ks.contiguous(), b, y, h, 1024, sc); del o
    return y.view(L, H * D), sc


def cross(q, k, v):
    """Every video token looks at all text tokens. q [L, H, 128], k and v [N, H, 128], bf16. Gives (int8 [L, H * 128], scales)."""
    H = q.shape[1]; vh, _, km, _, _ = F.k_side(k, v, 0, H, 1)
    qi, qs, _ = F.quant(q, 0, H, 128, None); ki, kc, _ = F.quant(k, 0, H, 64, km.contiguous()); N = kc.shape[1]
    lut = torch.ones(H, qs.shape[1], N, dtype=torch.int32, device=q.device); lut[..., 0] = 0
    return F.sparse(qi, ki, vh, lut, torch.full(lut.shape[:2], N, dtype=torch.int32, device=q.device), qs, kc, True)[0:2]
