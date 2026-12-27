"""Self-test for fdn_attn and fdn_small, for `python -m fullrate`: every kernel against plain float64 maths.
Needs no model and no SpargeAttn, under 1 GiB of the card and a few seconds."""
import types, torch, torch.nn.functional as N
from . import fdn_attn as A, fdn_small as S, wan_attn
D, bf = 128, torch.bfloat16


def rel(a, b): return ((a.double() - b.double()).norm() / b.double().norm()).item()
def refuses(f):
    try: f(); return False
    except (RuntimeError, TypeError): return True
def rows(s, n, L): return s.double().repeat_interleave(n, -1)[..., :L, None]  # one scale per n tokens -> one per token
def wide(q): return q[0].double() * q[1].double().repeat_interleave(128, 0)[:len(q[0])].repeat_interleave(128, 1)  # int8 [L, C] and its scales -> numbers
def close8(q, want, spare):  # int8 result: at most half a step off, plus what the maths before it may be off. A step is biggest / 128, so 127 is the cap
    step = q[1].double().repeat_interleave(128, 0)[:len(want)].repeat_interleave(128, 1); return bool(((wide(q) - torch.minimum(want, step * 127)).abs() <= step * .501 + spare).all())


def check(say):  # say(name, passed)
    dev = dict(device="cuda"); torch.manual_seed(5); R = lambda *s: torch.randn(*s, **dev)
    with torch.no_grad():
        for L, H, h0, nh, size in ((65, 2, 0, 2, 1.), (300, 4, 1, 3, 1.), (2500, 4, 0, 4, 1.), (2500, 2, 0, 2, 4.)):
            tag = f"{L} tokens, heads {h0}-{h0 + nh - 1} of {H}" + (", strong peaks" if size > 1 else "")
            q, k, v = ((R(L, H, D) * s).to(bf) for s in (size, 1., .7)); vb = (R(H * D) * .1).to(bf)
            pick = lambda x: x[:, h0:h0 + nh].transpose(0, 1).double(); Q, K = pick(q), pick(k); V = pick(v) + vb.view(1, H, D).double().transpose(0, 1)[h0:h0 + nh]
            fk, fq = K.softmax(-1), Q.softmax(-1)
            vh, kv, km, ks, rms = A.k_side(k, v, h0, nh, 8, vb, True); rms = rms.contiguous(); km = km.contiguous()
            say(f"attention sums, {tag}", rel(vh, V) < 4e-3 and rel(kv, fk.mT @ V) < 4e-3 and rel(km, K.mean(1)) < 1e-4 and rel(ks, fk.sum(1)) < 2e-3 and rel(rms, V.pow(2).mean(1).sqrt()) < 4e-3)
            good = True; made = []
            for x, X, n, mean in ((q, Q, 128, None), (k, K - km.double()[:, None], 64, km)):
                y, sc, pool = A.quant(x, h0, nh, n, mean); m = sc.shape[1]; pad = N.pad(X, (0, 0, 0, m * n - L)).view(nh, m, n, D); count = torch.full((m,), float(n), **dev); count[-1] = L - (m - 1) * n
                good &= rel(sc, pad.abs().amax((2, 3)) / 127) < 1e-5 and rel(pool, pad.sum(2) / count[None, :, None]) < 4e-3 and (y.double() - X / rows(sc, n, L)).abs().max().item() < .502; made += [y, sc.contiguous()]
            say(f"queries and keys to int8, {tag}", bool(good)); qi, qs, ki, kc = made
            vi, vs = A.v_int8(v, rms, h0, nh, vb); t = torch.arange(vs.shape[1] * 64, **dev); x = t % 16; place = t - x + x % 8 // 2 * 4 + x % 2 + x // 8 * 2  # the kernel's own token order
            back = vi.transpose(2, 3).flatten(1, 2)[:, place][:, :L].double() * rows(vs, 64, L) * rms.double()[:, None]
            say(f"values to int8, {tag}", bool(((back - V).abs() <= rows(vs, 64, L) * rms.double()[:, None] * .51 + V.abs() * 1e-5).all()))
            nq, nk = qs.shape[1], kc.shape[1]; top = max(1, nk // 3); idx = torch.rand(nh, nq, nk, **dev).topk(top, -1).indices.contiguous(); lut, cnt = A.make_lut(idx, nk)
            say(f"block list, {tag}", bool((cnt == top).all() and (lut[..., :top].cumsum(-1) == idx.sort(-1).values).all()))
            seen = torch.zeros(nh, nq, nk, dtype=torch.bool, **dev).scatter_(-1, idx, True).repeat_interleave(128, 1)[:, :L].repeat_interleave(64, 2)[:, :, :L]
            want = ((qi.double() * rows(qs, 128, L)) @ (ki.double() * rows(kc, 64, L)).mT / D ** .5).masked_fill(~seen, -float("inf")).softmax(-1) @ V; flat = want.transpose(0, 1).flatten(1)
            y = A.sparse(qi, ki, vh, lut, cnt, qs, kc)[0]; y8 = A.sparse(qi, ki, vh, lut, cnt, qs, kc, True); yi = A.sparse8(qi, ki, vi, lut, cnt, qs, kc, vs, rms)
            say(f"sparse attention, 16-bit values, {tag}", rel(y, want) < 4e-3); say(f"sparse attention, int8 result, {tag}", close8(y8, flat, 8e-3 * flat.abs().max().item()))
            say(f"sparse attention, int8 values, {tag}", rel(yi, want) < 2e-2)
            W, b = R(D, D) * .1, R(D) * .01; o = R(nh, L, D).to(bf); line = (fq @ (fk.mT @ V)) / (1e-5 + (fq * fk.sum(1)[:, None]).sum(-1, keepdim=True)) @ W.double().T + b.double() + o.double()
            mt = (W @ kv.mT).to(bf).contiguous(); ks = ks.contiguous(); out = torch.zeros(L, H, D, dtype=bf, **dev); A.finish(q, o, mt, ks, b, out, h0)
            o8, s8 = torch.zeros(L, H, D, dtype=torch.int8, **dev), torch.zeros(nq, H, **dev); A.finish(q, o, mt, ks, b, o8, h0, 1024, s8); part = (o8[:, h0:h0 + nh].flatten(1), s8[:, h0:h0 + nh])
            line = line.transpose(0, 1).flatten(1); rest = [h for h in range(H) if not h0 <= h < h0 + nh]
            say(f"linear branch and sum, {tag}", rel(out[:, h0:h0 + nh].flatten(1), line) < 5e-3 and close8(part, line, 2e-2 * line.abs().max().item()) and not out[:, rest].any() and not o8[:, rest].any())
        # the two whole paths as the block calls them; looking at every block, the answer needs no choice of blocks
        L, H = 1500, 4; q, k, v = (R(L, H, D).to(bf) for _ in range(3)); vb = (R(H * D) * .1).to(bf); sla = types.SimpleNamespace(topk=1., proj_l=torch.nn.Linear(D, D, **dev)); Q, K = (x.double().transpose(0, 1) for x in (q, k)); V = (v.double() + vb.double().view(H, D)).transpose(0, 1)
        fq, fk = Q.softmax(-1), K.softmax(-1); lin = (fq @ (fk.mT @ V)) / (1e-5 + (fq * fk.sum(1)[:, None]).sum(-1, keepdim=True)) @ sla.proj_l.weight.double().T + sla.proj_l.bias.double()
        want = ((Q @ K.mT / D ** .5).softmax(-1) @ V + lin).transpose(0, 1).flatten(1); one, two = wan_attn.attention(sla, q, k, v, 1, vb), wan_attn.attention(sla, q, k, v, 2, vb)
        say("whole self-attention", rel(wide(one), want) < 5e-2); say("same answer in one and two groups of heads", torch.equal(one[0], two[0]) and torch.equal(one[1], two[1]))
        k, v = R(512, H, D).to(bf), R(512, H, D).to(bf); want = ((Q @ k.double().transpose(0, 1).mT / D ** .5).softmax(-1) @ v.double().transpose(0, 1)).transpose(0, 1).flatten(1); say("whole cross attention", rel(wide(wan_attn.cross(q, k, v)), want) < 5e-2)
        for nk in (1, 65, 200):  # almost identical keys and a last block that is partly empty: the empty places must get no weight
            k, v = (R(1, H, D) + R(nk, H, D) * 1e-3).to(bf), R(nk, H, D).to(bf); want = ((Q @ k.double().transpose(0, 1).mT / D ** .5).softmax(-1) @ v.double().transpose(0, 1)).transpose(0, 1).flatten(1)
            say(f"cross attention, {nk} almost identical keys", rel(wide(wan_attn.cross(q, k, v)), want) < 5e-2)
        say("attention refuses wrong shapes", refuses(lambda: A.k_side(q[..., :64], q[..., :64], 0, 1)) and refuses(lambda: A.quant(q, 0, H, 64, None)) and refuses(lambda: A.finish(q.float(), q, q, q, q, q, 0)))
        for L in (1, 133, 700):
            C = 5120; x = (R(L, C) * 3 + R(1, C) * 2).to(bf); y, b = R(L, C).to(bf), (R(C) * .1).to(bf); e, s, m = R(C), 1 + .2 * R(C), .3 * R(C); eps = 1e-6
            exact = lambda X: torch.stack([X.mean(1), (X.var(1, unbiased=False) + eps).rsqrt()], 1); st = S.row_stats(x, eps); say(f"row numbers, {L} rows", rel(st, exact(x.double())) < 1e-4)
            X = x.double(); want = (X - X.mean(1, True)) * exact(X)[:, 1:] * s.double() + m.double(); say(f"norm to int8, {L} rows", close8(S.norm_quant(x, st, s, m), want, 1e-4 * want.abs().max().item()))
            z, step = x.clone(), x + (y + b) * e.to(bf); st = S.add_stats(z, y, b, e, eps); w = x.clone(); S.add_stats(w, y, b, None, eps); say(f"add with row numbers, {L} rows", torch.equal(z, step) and torch.equal(w, x + (y + b)) and rel(st, exact(step.double())) < 1e-4)
            f, b = (R(L, 13824) * 2).to(bf), (R(13824) * .1).to(bf); g = f.double() + b.double(); say(f"gelu to int8, {L} rows", close8(S.act_quant(f, b, True), N.gelu(g, approximate="tanh"), 1e-4) and close8(S.act_quant(f, b, False), g, 1e-4))
        say("small steps refuse wrong shapes", refuses(lambda: S.row_stats(f.float(), eps)) and refuses(lambda: S.act_quant(f, b[:128].contiguous(), True)) and refuses(lambda: S.norm_quant(x, st, s[:8].contiguous(), m)))
