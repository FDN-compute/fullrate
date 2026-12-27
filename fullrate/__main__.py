"""python -m fullrate : checks every kernel against plain maths, then times the big one."""
import sys, time, torch
import fullrate as fk
bad = 0
def say(name, ok, note=""):
    global bad; bad += not ok; print(f"{'ok  ' if ok else 'FAIL'} {name} {note}", flush=True)
if not torch.cuda.is_available():
    sys.exit("No NVIDIA card found")
print(torch.cuda.get_device_name(0)); torch.manual_seed(0); D = dict(device="cuda"); bf = torch.bfloat16
off = lambda y, want: ((y.double() - want.double()).abs() / (want.double().abs() + 1e-30))
def pair(m, n, k):
    s = lambda r: torch.rand((r + 127) // 128, k // 128, **D) * .01 + .001
    return torch.randint(-127, 128, (m, k), dtype=torch.int8, **D), s(m), torch.randint(-127, 128, (n, k), dtype=torch.int8, **D), s(n)
for m, n, k in ((1, 8, 128), (300, 264, 256), (1000, 5120, 1408)):  # sizes that don't fill the last tile, too
    A, a, B, b = pair(m, n, k); want = torch.zeros(m, n, dtype=torch.float64, **D); size = want.clone(); r, c = torch.arange(m, **D) // 128, torch.arange(n, **D) // 128
    for q in range(k // 128):
        part = (A[:, q * 128:q * 128 + 128].double() @ B[:, q * 128:q * 128 + 128].double().T) * a[r, q].double()[:, None] * b[c, q].double()[None]; want += part; size += part.abs()
    y = fk.int8_matmul(A, a, B, b).double(); say(f"int8_matmul {m}x{n}x{k}", bool(((y - want).abs() <= want.abs() * 2**-8 + size * 2**-20).all()))
x = torch.randn(513, 5120, dtype=bf, **D); y = torch.empty_like(x); s, b = torch.rand(5120, **D) + .5, torch.randn(5120, **D)
fk.fdn_ops.row_norm(x, y, "layer", s=s, b=b, eps=1e-6); w = torch.nn.functional.layer_norm(x.float(), (5120,), eps=1e-6) * s + b; say("layer norm", bool(((y.float() - w).abs() <= w.abs() * 2**-8 + 1e-5).all()))
fk.fdn_ops.row_norm(x, y, "rms", s=s, eps=1e-6); w = x.float() * torch.rsqrt(x.float().pow(2).mean(1, True) + 1e-6) * s; say("rms norm", bool((off(y, w) <= 2**-8 + 1e-5).all()))
bias = torch.randn(5120, dtype=bf, **D); y = x.clone(); fk.fdn_ops.elem("bias", y, bias); say("bias", torch.equal(y, x + bias))
y = x.clone(); fk.fdn_ops.elem("gelu", y, bias); say("gelu", torch.equal(y, torch.nn.functional.gelu(x + bias, approximate="tanh")))
for c in (96, 192, 384):
    v = torch.randn(3, 17, 23, c, dtype=bf, **D); s = torch.rand(c, **D) * c**.5; y = torch.empty_like(v); fk.fdn_vae.norm_act(v, y, s, True)
    w = torch.nn.functional.silu(torch.nn.functional.normalize(v.double(), dim=-1) * s); say(f"norm + silu, {c} channels", bool((off(y, w) <= 2**-8 + 1e-5).all()))
v = torch.randn(3, 17, 23, 384, dtype=bf, **D); y = torch.empty(6, 34, 46, 192, dtype=bf, **D); fk.fdn_vae.up2(v, y)
w = v.view(3, 17, 23, 2, 192).permute(0, 3, 1, 2, 4).flatten(0, 1).repeat_interleave(2, 1).repeat_interleave(2, 2); say("enlarge and split frames", torch.equal(y, w))
from fullrate.selftest_attn import check as check_attn; check_attn(say)
from fullrate.selftest_conv import check; from fullrate.wan_vae import pack, pack4; check(fk.fdn_conv, pack, pack4, say)
A, a, B, b = pair(32760, 13824, 5120); fk.int8_matmul(A, a, B, b); torch.cuda.synchronize(); t = time.perf_counter()
for _ in range(5): fk.int8_matmul(A, a, B, b)
torch.cuda.synchronize(); t = (time.perf_counter() - t) / 5; print(f"speed: {t * 1e3:.1f} ms for a 480p feed-forward multiply, {2 * 32760 * 13824 * 5120 / t / 1e12:.0f} trillion operations a second")
print("ALL PASSED" if not bad else f"{bad} FAILED"); sys.exit(bool(bad))
