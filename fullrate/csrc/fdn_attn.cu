// fdn_attn: everything in and around the sparse attention of a Wan2.2 block, in six passes.
//  k_side   : for keys and values: softmax(k), softmax(k)^T v, sums of k and softmax(k), v as fp16
//  quant    : one block of tokens: optional mean removal, average, int8 values and their scale
//  make_lut : chosen block numbers -> sorted list of steps, the form the attention kernel reads
//  v_int8   : values as int8, arranged for sparse8
//  sparse   : softmax attention of every 128-token query block over its chosen 64-token key blocks
//  sparse8  : the same with int8 values and uint8 weights, about twice as cheap in the tensor cores
//  finish   : softmax(q) (k^T v) W^T / norm + bias + sparse result, written back as [L, H, D]
// Input is bf16 [L, H, 128] as the block holds it; the attention kernel wants [H, L, 128].
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#define DEV __device__ __forceinline__
constexpr int D = 128, T = 64;  // head size; tokens per round
struct F4 { float v[4]; };
DEV float up(uint32_t h) { return __uint_as_float(h << 16); }
DEV F4 un(uint2 u) { return {{up(u.x & 0xffff), up(u.x >> 16), up(u.y & 0xffff), up(u.y >> 16)}}; }
DEV uint32_t pk(float a, float b) { const __nv_bfloat162 p = __floats2bfloat162_rn(a, b); return *reinterpret_cast<const uint32_t*>(&p); }
DEV uint2 pk4(const F4& f) { return make_uint2(pk(f.v[0], f.v[1]), pk(f.v[2], f.v[3])); }
DEV uint32_t ph(float a, float b) { const __half2 p = __floats2half2_rn(a, b); return *reinterpret_cast<const uint32_t*>(&p); }
DEV float wmax(float x) { for (int d = 16; d; d >>= 1) x = fmaxf(x, __shfl_xor_sync(~0u, x, d)); return x; }
DEV float wsum(float x) { for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(~0u, x, d); return x; }
// One token per warp, four numbers per thread.
DEV F4 softmax(const F4& f) {
  const float m = wmax(fmaxf(fmaxf(f.v[0], f.v[1]), fmaxf(f.v[2], f.v[3])));
  F4 e; float s = 0; for (int i = 0; i < 4; i++) { e.v[i] = __expf(f.v[i] - m); s += e.v[i]; }
  s = 1.0f / wsum(s); for (int i = 0; i < 4; i++) e.v[i] *= s;
  return e;
}
// 256-byte rows. The XOR spreads the 8 rows of an ldmatrix over different memory banks.
DEV uint32_t sm_at(int row, int chunk) { return row * 256 + ((chunk ^ (row & 7)) << 4); }
DEV void ldT(uint32_t a, uint32_t* r) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a)); }
DEV void ldN(uint32_t a, uint32_t* r) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a)); }
DEV void mma(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#define SM2(p, off) (*reinterpret_cast<uint2*>((p) + (off)))
#define SM1(p, off) (*reinterpret_cast<uint32_t*>((p) + (off)))

struct KArgs { const uint2 *k, *v, *vb; uint2* vh; float *kv, *km, *ks, *vv; int L, H, per; };
__global__ void k_kernel(KArgs p) {
  __shared__ __align__(16) char K[T * 256], V[T * 256];
  const int t = threadIdx.x, l = t & 31, w = t >> 5, h = blockIdx.x, part = blockIdx.y, g = l >> 2, u = (l & 3) * 2;
  const uint32_t KA = __cvta_generic_to_shared(K), VA = __cvta_generic_to_shared(V);
  const int m0 = (w & 3) * 32, n0 = (w >> 2) * 64, r8 = l & 7, mat = l >> 3;
  F4 vb = {{0, 0, 0, 0}}; if (p.vb) vb = un(p.vb[h * 32 + l]);
  float acc[2][8][4] = {}, sk[4] = {}, ss[4] = {}, sq[4] = {};
  const int end = min(p.L, (part + 1) * p.per);
  for (int base = part * p.per; base < end; base += T) {
    for (int i = 0; i < T / 8; i++) {
      const int r = w * (T / 8) + i, tok = base + r; uint2 a = make_uint2(0, 0), b = a;
      if (tok < p.L) {
        const int64_t s = (static_cast<int64_t>(tok) * p.H + h) * 32 + l;
        const F4 f = un(p.k[s]); b = p.v[s]; if (p.vb) { F4 z = un(b); for (int j = 0; j < 4; j++) z.v[j] += vb.v[j]; b = pk4(z); }
        a = pk4(softmax(f)); const F4 c = un(a), e = un(b);
        for (int j = 0; j < 4; j++) { sk[j] += f.v[j]; ss[j] += c.v[j]; sq[j] += e.v[j] * e.v[j]; }
        if (p.vh) p.vh[(static_cast<int64_t>(h) * p.L + tok) * 32 + l] = make_uint2(ph(e.v[0], e.v[1]), ph(e.v[2], e.v[3]));
      }
      const uint32_t o = sm_at(r, l >> 1) + (l & 1) * 8; SM2(K, o) = a; SM2(V, o) = b;
    }
    __syncthreads();
    for (int kk = 0; kk < T; kk += 16) {
      uint32_t A[2][4], B[8][2], q[4];
      for (int i = 0; i < 2; i++) ldT(KA + sm_at(kk + r8 + (mat >> 1) * 8, (m0 + i * 16) / 8 + (mat & 1)), A[i]);
      for (int j = 0; j < 4; j++) { ldT(VA + sm_at(kk + r8 + (mat & 1) * 8, (n0 + j * 16) / 8 + (mat >> 1)), q); B[2 * j][0] = q[0]; B[2 * j][1] = q[1]; B[2 * j + 1][0] = q[2]; B[2 * j + 1][1] = q[3]; }
      for (int i = 0; i < 2; i++) for (int j = 0; j < 8; j++) mma(acc[i][j], A[i], B[j]);
    }
    __syncthreads();
  }
  const int64_t P = static_cast<int64_t>(h) * gridDim.y + part;
  for (int i = 0; i < 2; i++) for (int j = 0; j < 8; j++) for (int c = 0; c < 2; c++)
    reinterpret_cast<float2*>(p.kv + P * D * D + (m0 + i * 16 + g + c * 8) * D + n0 + j * 8 + u)[0] = make_float2(acc[i][j][2 * c], acc[i][j][2 * c + 1]);
  float4 *a = reinterpret_cast<float4*>(K), *b = reinterpret_cast<float4*>(V);
  a[t] = make_float4(sk[0], sk[1], sk[2], sk[3]); b[t] = make_float4(ss[0], ss[1], ss[2], ss[3]); __syncthreads();
  if (w == 0) {
    float4 x = a[l], y = b[l];
    for (int i = 1; i < 8; i++) { const float4 c = a[i * 32 + l], d = b[i * 32 + l]; x.x += c.x; x.y += c.y; x.z += c.z; x.w += c.w; y.x += d.x; y.y += d.y; y.z += d.z; y.w += d.w; }
    reinterpret_cast<float4*>(p.km + P * D)[l] = x; reinterpret_cast<float4*>(p.ks + P * D)[l] = y;
  }
  __syncthreads(); a[t] = make_float4(sq[0], sq[1], sq[2], sq[3]); __syncthreads();
  if (w == 0) { float4 x = a[l]; for (int i = 1; i < 8; i++) { const float4 c = a[i * 32 + l]; x.x += c.x; x.y += c.y; x.z += c.z; x.w += c.w; } reinterpret_cast<float4*>(p.vv + P * D)[l] = x; }
}

struct QArgs { const uint2* x; const float4* mean; uint32_t* y; uint2* pool; float* scale; int L, H; };
template <int BS, bool MEAN> __global__ void q_kernel(QArgs p) {
  __shared__ float4 S[256]; __shared__ float M[8];
  constexpr int N = BS / 8; const int t = threadIdx.x, l = t & 31, w = t >> 5, b = blockIdx.x, h = blockIdx.y;
  float4 m = make_float4(0, 0, 0, 0); if (MEAN) m = p.mean[h * 32 + l];
  F4 f[N]; float s[4] = {}, mx = 0; const int n = min(BS, p.L - b * BS);
  for (int i = 0; i < N; i++) {
    const int r = w * N + i; f[i] = {{0, 0, 0, 0}};
    if (r < n) { f[i] = un(p.x[(static_cast<int64_t>(b * BS + r) * p.H + h) * 32 + l]); if (MEAN) { f[i].v[0] -= m.x; f[i].v[1] -= m.y; f[i].v[2] -= m.z; f[i].v[3] -= m.w; } }
    for (int j = 0; j < 4; j++) { s[j] += f[i].v[j]; mx = fmaxf(mx, fabsf(f[i].v[j])); }
  }
  mx = wmax(mx); if (l == 0) M[w] = mx; S[t] = make_float4(s[0], s[1], s[2], s[3]); __syncthreads();
  for (int i = 0; i < 8; i++) mx = fmaxf(mx, M[i]);
  const float sc = mx / 127.0f + 1e-7f, inv = 1.0f / sc; const int64_t nb = gridDim.x;
  if (t == 0) p.scale[h * nb + b] = sc;
  if (w == 0) { F4 a = {{0, 0, 0, 0}}; for (int i = 0; i < 8; i++) { const float4 c = S[i * 32 + l]; a.v[0] += c.x; a.v[1] += c.y; a.v[2] += c.z; a.v[3] += c.w; } for (int j = 0; j < 4; j++) a.v[j] /= n; p.pool[(h * nb + b) * 32 + l] = pk4(a); }
  for (int i = 0; i < N; i++) {
    const int r = w * N + i; if (r >= n) break; uint32_t o = 0;
    for (int j = 0; j < 4; j++) { const float z = f[i].v[j] * inv; o |= (static_cast<uint32_t>(static_cast<int>(z + copysignf(0.5f, z))) & 0xff) << (8 * j); }
    p.y[(static_cast<int64_t>(h) * p.L + b * BS + r) * 32 + l] = o;
  }
}

struct LArgs { const int64_t* idx; int *lut, *cnt; int top, K; };
__global__ void lut_kernel(LArgs p) {  // one row per block of 32 threads; K <= 4096
  __shared__ uint32_t bits[128]; const int t = threadIdx.x; const int64_t row = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  for (int i = t; i < 128; i += 32) bits[i] = 0; __syncthreads();
  for (int i = t; i < p.top; i += 32) { const int v = static_cast<int>(p.idx[row * p.top + i]); atomicOr(&bits[v >> 5], 1u << (v & 31)); }
  __syncthreads();
  if (t == 0) {
    int n = 0, last = 0; int* out = p.lut + row * p.K;
    for (int i = 0; i < (p.K + 31) / 32; i++) for (uint32_t b = bits[i]; b; b &= b - 1) { const int v = i * 32 + __ffs(b) - 1; out[n++] = v - last; last = v; }
    p.cnt[row] = n;
  }
}

// Sparse attention. One block of 256 threads owns 128 query tokens; each warp owns 16 of them for the whole run, so a row's
// maximum and sum need only two shuffles, the queries stay in registers, and the scores come out of the int8 multiply in the
// very places the fp16 multiply wants its left side. The next key block is copied in while the present one is computed.
struct SArgs { const char *q, *k, *v; const int *lut, *cnt; const float *qs, *ks; uint32_t* o; int L, LK, K, H; float c; float* sc; };
DEV uint32_t sm8(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 4); }
DEV void cp16(uint32_t d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(s)); }
DEV float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV void mma8(int* d, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// The int8 sums start from the bits of 1.5 * 2^23, so read as a float they are 1.5 * 2^23 + sum: no slow int-to-float step.
constexpr int MB = 0x4B400000; constexpr float MF = 12582912.0f;
DEV float fl(int v) { return __int_as_float(v) - MF; }
// fp16 in, fp16 sum. On consumer Ampere cards this runs twice as fast as the form with a 32-bit sum (measured: 167 against 83 T/s).
DEV void mmah(uint32_t* d, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DEV void addh(float* f, uint32_t h) { const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&h)); f[0] += x.x; f[1] += x.y; }
constexpr uint32_t KB = 64 * 128, VB = 64 * 256;
extern __shared__ __align__(16) char buf[];
template <bool Q8> __global__ void s_kernel(SArgs p) {
  const int t = threadIdx.x, l = t & 31, w = t >> 5, b = blockIdx.x, h = blockIdx.y, g = l >> 2, u = (l & 3) * 2, r8 = l & 7, mat = l >> 3;
  const uint32_t KA = __cvta_generic_to_shared(buf), VA = KA + 2 * KB;
  const int64_t row = static_cast<int64_t>(h) * gridDim.x + b, head = static_cast<int64_t>(h) * p.L, headk = static_cast<int64_t>(h) * p.LK; const int nk = (p.LK + 63) / 64;
  const char *K0 = p.k + headk * 128, *V0 = p.v + headk * 256; const int* lut = p.lut + row * p.K; const int n = p.cnt[row];
  for (int c = t; c < 1024; c += 256) { const int r = c >> 3, tok = b * 128 + r; const uint32_t d = sm8(r, c & 7); *reinterpret_cast<uint4*>(buf + d) = tok < p.L ? *reinterpret_cast<const uint4*>(p.q + (head + tok) * 128 + (c & 7) * 16) : make_uint4(0, 0, 0, 0); }
  __syncthreads();
  uint32_t Q[4][4]; for (int s = 0; s < 4; s++) ldN(KA + sm8(w * 16 + r8 + (mat & 1) * 8, 2 * s + (mat >> 1)), Q[s]);
  __syncthreads();
  const auto fetch = [&](int id, int st, int sv) {
    const int base = id * 64;
    for (int c = t; c < 512; c += 256) { const int r = c >> 3; const uint32_t d = st * KB + sm8(r, c & 7); if (base + r < p.LK) cp16(KA + d, K0 + (static_cast<int64_t>(base) + r) * 128 + (c & 7) * 16); else *reinterpret_cast<uint4*>(buf + d) = make_uint4(0, 0, 0, 0); }
    for (int c = t; c < 1024; c += 256) { const int r = c >> 4; const uint32_t d = sv * VB + sm_at(r, c & 15); if (base + r < p.LK) cp16(VA + d, V0 + (static_cast<int64_t>(base) + r) * 256 + (c & 15) * 16); else *reinterpret_cast<uint4*>(buf + 2 * KB + d) = make_uint4(0, 0, 0, 0); }
    asm volatile("cp.async.commit_group;");
  };
  const float qc = p.qs[row] * p.c; const float* ks = p.ks + static_cast<int64_t>(h) * nk;
  // Two warps share one tensor core. Warps 0-3 meet the others before a block's scores, warps 4-7 between scores and values.
  // So half the warps do the plain arithmetic while the other half keep the tensor cores busy.
  const bool late = w >= 4;
  int id = 0, nx = lut[0], n2 = n > 1 ? lut[1] : 0; float kc = 0, kn = ks[nx];
  fetch(nx, 0, 0);
  const auto meet = [&](int i) {  // block i is in shared memory for all; start copying block i + 1
    asm volatile("cp.async.wait_group 0;"); __syncthreads();
    id = nx; kc = kn;
    if (i + 1 < n) { nx = id + n2; fetch(nx, (i + 1) & 1, (i + 1) % 3); kn = ks[nx]; n2 = i + 2 < n ? lut[i + 2] : 0; }
  };
  float acc[16][4] = {}, m0 = -INFINITY, m1 = -INFINITY, l0 = 0, l1 = 0;
  if (late) meet(0);
  for (int i = 0; i < n; i++) {
    if (!late) meet(i);
    const int st = i & 1, sv = i % 3;
    int s[8][4]; for (int j = 0; j < 8; j++) for (int c = 0; c < 4; c++) s[j][c] = MB;
    for (int k = 0; k < 4; k++) for (int j = 0; j < 8; j += 2) { uint32_t q[4]; ldN(KA + st * KB + sm8(j * 8 + r8 + (mat >> 1) * 8, 2 * k + (mat & 1)), q); mma8(s[j], Q[k], q); mma8(s[j + 1], Q[k], q + 2); }
    const int valid = p.LK - id * 64;
    if (valid < 64) for (int j = 0; j < 8; j++) for (int c = 0; c < 2; c++) if (j * 8 + u + c >= valid) s[j][c] = s[j][c + 2] = MB - (1 << 22);
    float f[8][4]; for (int j = 0; j < 8; j++) for (int c = 0; c < 4; c++) f[j][c] = fl(s[j][c]);
    if (valid < 64) for (int j = 0; j < 8; j++) for (int c = 0; c < 2; c++) if (j * 8 + u + c >= valid) f[j][c] = f[j][c + 2] = -INFINITY;  // empty places get no weight at all
    float a0 = f[0][0], a1 = f[0][2]; for (int j = 0; j < 8; j++) { a0 = fmaxf(a0, fmaxf(f[j][0], f[j][1])); a1 = fmaxf(a1, fmaxf(f[j][2], f[j][3])); }
    const float c = qc * kc; a0 *= c; a1 *= c;
    a0 = fmaxf(a0, __shfl_xor_sync(~0u, a0, 1)); a1 = fmaxf(a1, __shfl_xor_sync(~0u, a1, 1)); a0 = fmaxf(a0, __shfl_xor_sync(~0u, a0, 2)); a1 = fmaxf(a1, __shfl_xor_sync(~0u, a1, 2));
    if (a0 > m0) { const float e = ex2(m0 - a0); for (int j = 0; j < 16; j++) { acc[j][0] *= e; acc[j][1] *= e; } l0 *= e; m0 = a0; }
    if (a1 > m1) { const float e = ex2(m1 - a1); for (int j = 0; j < 16; j++) { acc[j][2] *= e; acc[j][3] *= e; } l1 *= e; m1 = a1; }
    uint32_t P[8][2];
    for (int j = 0; j < 8; j++) {
      const float e0 = ex2(f[j][0] * c - m0), e1 = ex2(f[j][1] * c - m0), e2 = ex2(f[j][2] * c - m1), e3 = ex2(f[j][3] * c - m1);
      l0 += e0 + e1; l1 += e2 + e3; P[j][0] = ph(e0, e1); P[j][1] = ph(e2, e3);
    }
    if (late && i + 1 < n) meet(i + 1);
    // The 64 keys of one block are summed in fp16, then added to the 32-bit totals.
    uint32_t part[16][2] = {};
    for (int k = 0; k < 4; k++) {
      const uint32_t A[4] = {P[2 * k][0], P[2 * k][1], P[2 * k + 1][0], P[2 * k + 1][1]};
      for (int j = 0; j < 16; j += 2) { uint32_t q[4]; ldT(VA + sv * VB + sm_at(k * 16 + r8 + (mat & 1) * 8, j + (mat >> 1)), q); mmah(part[j], A, q); mmah(part[j + 1], A, q + 2); }
    }
    for (int j = 0; j < 16; j++) { addh(acc[j], part[j][0]); addh(acc[j] + 2, part[j][1]); }
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l1 += __shfl_xor_sync(~0u, l1, 1); l0 += __shfl_xor_sync(~0u, l0, 2); l1 += __shfl_xor_sync(~0u, l1, 2);
  l0 = 1.0f / l0; l1 = 1.0f / l1; const int tok = b * 128 + w * 16 + g;
  if (Q8) {  // straight to int8, laid out as the next int8 layer reads it: [L, H * 128]
    float mx = 1e-8f; for (int j = 0; j < 16; j++) { acc[j][0] *= l0; acc[j][1] *= l0; acc[j][2] *= l1; acc[j][3] *= l1; }
    if (tok < p.L) for (int j = 0; j < 16; j++) mx = fmaxf(mx, fmaxf(fabsf(acc[j][0]), fabsf(acc[j][1])));
    if (tok + 8 < p.L) for (int j = 0; j < 16; j++) mx = fmaxf(mx, fmaxf(fabsf(acc[j][2]), fabsf(acc[j][3])));
    float* M = reinterpret_cast<float*>(buf); mx = wmax(mx); __syncthreads(); if (l == 0) M[w] = mx; __syncthreads(); for (int i = 0; i < 8; i++) mx = fmaxf(mx, M[i]);
    if (t == 0) p.sc[static_cast<int64_t>(b) * p.H + h] = mx / 128.0f; const float k = 128.0f / mx; char* y = reinterpret_cast<char*>(p.o);
    for (int c = 0; c < 2; c++) if (tok + c * 8 < p.L) for (int j = 0; j < 16; j++) {
      uint32_t o = 0; for (int i = 0; i < 2; i++) o |= (__float_as_uint(fminf(acc[j][2 * c + i] * k, 127.0f) + 12582912.0f) & 0xff) << (8 * i);
      *reinterpret_cast<uint16_t*>(y + (static_cast<int64_t>(tok + c * 8) * p.H + h) * 128 + j * 8 + u) = o;
    }
    return;
  }
  uint32_t* o = p.o + (head + tok) * 64 + u / 2;
  if (tok < p.L) for (int j = 0; j < 16; j++) o[j * 4] = pk(acc[j][0] * l0, acc[j][1] * l0);
  if (tok + 8 < p.L) for (int j = 0; j < 16; j++) o[8 * 64 + j * 4] = pk(acc[j][2] * l1, acc[j][3] * l1);
}

// The same attention with int8 values and uint8 weights: half the tensor core time, half the value traffic.
struct IArgs { const char *q, *k, *v; const int *lut, *cnt; const float *qs, *ks, *vs, *w; uint32_t* o; int L, LK, K; float c; };
DEV void mmau(int* d, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__global__ void i_kernel(IArgs p) {
  const int t = threadIdx.x, l = t & 31, w = t >> 5, b = blockIdx.x, h = blockIdx.y, g = l >> 2, u = (l & 3) * 2, r8 = l & 7, mat = l >> 3;
  const uint32_t KA = __cvta_generic_to_shared(buf), VA = KA + 2 * KB; constexpr uint32_t VB = 128 * 64;  // values: 128 rows (one per output column) of 64 int8 tokens
  const auto v_at = [](int r, int c) { return static_cast<uint32_t>(r * 64 + ((c ^ ((r >> 1) & 3)) << 4)); };
  const int64_t row = static_cast<int64_t>(h) * gridDim.x + b, head = static_cast<int64_t>(h) * p.L, headk = static_cast<int64_t>(h) * p.LK; const int nk = (p.LK + 63) / 64;
  const char *K0 = p.k + headk * 128, *V0 = p.v + static_cast<int64_t>(h) * ((p.LK + 63) / 64) * VB; const int* lut = p.lut + row * p.K; const int n = p.cnt[row];
  for (int c = t; c < 1024; c += 256) { const int r = c >> 3, tok = b * 128 + r; const uint32_t d = sm8(r, c & 7); *reinterpret_cast<uint4*>(buf + d) = tok < p.L ? *reinterpret_cast<const uint4*>(p.q + (head + tok) * 128 + (c & 7) * 16) : make_uint4(0, 0, 0, 0); }
  __syncthreads();
  uint32_t Q[4][4]; for (int s = 0; s < 4; s++) ldN(KA + sm8(w * 16 + r8 + (mat & 1) * 8, 2 * s + (mat >> 1)), Q[s]);
  __syncthreads();
  const auto fetch = [&](int id, int st, int sv) {
    const int base = id * 64;
    for (int c = t; c < 512; c += 256) { const int r = c >> 3; const uint32_t d = st * KB + sm8(r, c & 7); if (base + r < p.LK) cp16(KA + d, K0 + (static_cast<int64_t>(base) + r) * 128 + (c & 7) * 16); else *reinterpret_cast<uint4*>(buf + d) = make_uint4(0, 0, 0, 0); }
    for (int c = t; c < 512; c += 256) cp16(VA + sv * VB + v_at(c >> 2, c & 3), V0 + static_cast<int64_t>(id) * VB + c * 16);
    asm volatile("cp.async.commit_group;");
  };
  const float qc = p.qs[row] * p.c; const float* ks = p.ks + static_cast<int64_t>(h) * nk;
  // Two warps share one tensor core. Warps 0-3 meet the others before a block's scores, warps 4-7 between scores and values.
  // So half the warps do the plain arithmetic while the other half keep the tensor cores busy.
  const bool late = w >= 4;
  int id = 0, nx = lut[0], n2 = n > 1 ? lut[1] : 0; float kc = 0, kn = ks[nx], wc = 0, wn = p.vs[static_cast<int64_t>(h) * nk + nx];
  fetch(nx, 0, 0);
  const auto meet = [&](int i) {  // block i is in shared memory for all; start copying block i + 1
    asm volatile("cp.async.wait_group 0;"); __syncthreads();
    id = nx; kc = kn; wc = wn;
    if (i + 1 < n) { nx = id + n2; fetch(nx, (i + 1) & 1, (i + 1) % 3); kn = ks[nx]; wn = p.vs[static_cast<int64_t>(h) * nk + nx]; n2 = i + 2 < n ? lut[i + 2] : 0; }
  };
  float acc[16][4] = {}, m0 = -INFINITY, m1 = -INFINITY, l0 = 0, l1 = 0;
  if (late) meet(0);
  for (int i = 0; i < n; i++) {
    if (!late) meet(i);
    const int st = i & 1, sv = i % 3;
    int s[8][4]; for (int j = 0; j < 8; j++) for (int c = 0; c < 4; c++) s[j][c] = MB;
    for (int k = 0; k < 4; k++) for (int j = 0; j < 8; j += 2) { uint32_t q[4]; ldN(KA + st * KB + sm8(j * 8 + r8 + (mat >> 1) * 8, 2 * k + (mat & 1)), q); mma8(s[j], Q[k], q); mma8(s[j + 1], Q[k], q + 2); }
    const int valid = p.LK - id * 64;
    if (valid < 64) for (int j = 0; j < 8; j++) for (int c = 0; c < 2; c++) if (j * 8 + u + c >= valid) s[j][c] = s[j][c + 2] = MB - (1 << 22);
    float f[8][4]; for (int j = 0; j < 8; j++) for (int c = 0; c < 4; c++) f[j][c] = fl(s[j][c]);
    if (valid < 64) for (int j = 0; j < 8; j++) for (int c = 0; c < 2; c++) if (j * 8 + u + c >= valid) f[j][c] = f[j][c + 2] = -INFINITY;  // empty places get no weight at all
    float a0 = f[0][0], a1 = f[0][2]; for (int j = 0; j < 8; j++) { a0 = fmaxf(a0, fmaxf(f[j][0], f[j][1])); a1 = fmaxf(a1, fmaxf(f[j][2], f[j][3])); }
    const float c = qc * kc; a0 *= c; a1 *= c;
    a0 = fmaxf(a0, __shfl_xor_sync(~0u, a0, 1)); a1 = fmaxf(a1, __shfl_xor_sync(~0u, a1, 1)); a0 = fmaxf(a0, __shfl_xor_sync(~0u, a0, 2)); a1 = fmaxf(a1, __shfl_xor_sync(~0u, a1, 2));
    if (a0 > m0) { const float e = ex2(m0 - a0); for (int j = 0; j < 16; j++) { acc[j][0] *= e; acc[j][1] *= e; } l0 *= e; m0 = a0; }
    if (a1 > m1) { const float e = ex2(m1 - a1); for (int j = 0; j < 16; j++) { acc[j][2] *= e; acc[j][3] *= e; } l1 *= e; m1 = a1; }
    // Weights become uint8 with their own scale for every row and key block (the block's biggest weight is 255), so small
    // blocks keep their detail. The int32 sums are exact; the row's share, 2^(block maximum - row maximum), goes on afterwards.
    const float r0 = ex2(a0 - m0) / 255.0f, r1 = ex2(a1 - m1) / 255.0f; float z0 = 0, z1 = 0; uint32_t P[8][2];
    for (int j = 0; j < 8; j++) {
      const float e0 = ex2(f[j][0] * c - a0) * 255.0f + MF, e1 = ex2(f[j][1] * c - a0) * 255.0f + MF, e2 = ex2(f[j][2] * c - a1) * 255.0f + MF, e3 = ex2(f[j][3] * c - a1) * 255.0f + MF;
      z0 += (e0 - MF) + (e1 - MF); z1 += (e2 - MF) + (e3 - MF);
      P[j][0] = (__float_as_uint(e0) & 0xff) | (__float_as_uint(e1) & 0xff) << 8; P[j][1] = (__float_as_uint(e2) & 0xff) | (__float_as_uint(e3) & 0xff) << 8;
    }
    l0 += z0 * r0; l1 += z1 * r1;
    const float g0 = r0 * wc, g1 = r1 * wc;  // before the next block's scale arrives
    if (late && i + 1 < n) meet(i + 1);
    int part[16][4]; for (int j = 0; j < 16; j++) for (int c = 0; c < 4; c++) part[j][c] = MB;
    for (int k = 0; k < 2; k++) {
      const int o = 4 * k; const uint32_t A[4] = {P[o][0] | P[o + 1][0] << 16, P[o][1] | P[o + 1][1] << 16, P[o + 2][0] | P[o + 3][0] << 16, P[o + 2][1] | P[o + 3][1] << 16};
      for (int j = 0; j < 16; j += 2) { uint32_t q[4]; ldN(VA + sv * VB + v_at(j * 8 + r8 + (mat >> 1) * 8, 2 * k + (mat & 1)), q); mmau(part[j], A, q); mmau(part[j + 1], A, q + 2); }
    }
    for (int j = 0; j < 16; j++) { acc[j][0] += fl(part[j][0]) * g0; acc[j][1] += fl(part[j][1]) * g0; acc[j][2] += fl(part[j][2]) * g1; acc[j][3] += fl(part[j][3]) * g1; }
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l1 += __shfl_xor_sync(~0u, l1, 1); l0 += __shfl_xor_sync(~0u, l0, 2); l1 += __shfl_xor_sync(~0u, l1, 2);
  l0 = 1.0f / l0; l1 = 1.0f / l1; const int tok = b * 128 + w * 16 + g;
  const float* rw = p.w + h * 128;
  uint32_t* o = p.o + (head + tok) * 64 + u / 2;
  if (tok < p.L) for (int j = 0; j < 16; j++) o[j * 4] = pk(acc[j][0] * l0 * rw[j * 8 + u], acc[j][1] * l0 * rw[j * 8 + u + 1]);
  if (tok + 8 < p.L) for (int j = 0; j < 16; j++) o[8 * 64 + j * 4] = pk(acc[j][2] * l1 * rw[j * 8 + u], acc[j][3] * l1 * rw[j * 8 + u + 1]);
}

// Values to int8 for i_kernel. Every column is first divided by its usual size w (root mean square over the head), then each
// 64-token block gets one scale. A block is stored as 128 rows, one per column, of 64 tokens. The token order inside is the order
// in which the threads of a warp hold the weights after the int8 multiply, so no weight has to move between threads.
struct VArgs { const uint2 *v, *vb; const float4* w; uint32_t* y; float* vs; int L, H; };
__global__ void v_kernel(VArgs p) {
  __shared__ __align__(16) char S[64 * 128]; __shared__ float M[8]; const int t = threadIdx.x, l = t & 31, w = t >> 5, b = blockIdx.x, h = blockIdx.y;
  F4 f[8], c = {{0, 0, 0, 0}}; if (p.vb) c = un(p.vb[h * 32 + l]); const float4 d = p.w[h * 32 + l]; const float inv[4] = {1 / d.x, 1 / d.y, 1 / d.z, 1 / d.w}; float mx = 1e-8f;
  for (int i = 0; i < 8; i++) { const int tok = b * 64 + w * 8 + i; f[i] = {{0, 0, 0, 0}}; if (tok < p.L) { f[i] = un(p.v[(static_cast<int64_t>(tok) * p.H + h) * 32 + l]); for (int j = 0; j < 4; j++) { f[i].v[j] = (f[i].v[j] + c.v[j]) * inv[j]; mx = fmaxf(mx, fabsf(f[i].v[j])); } } }
  mx = wmax(mx); if (l == 0) M[w] = mx; __syncthreads(); for (int i = 0; i < 8; i++) mx = fmaxf(mx, M[i]);
  if (t == 0) p.vs[static_cast<int64_t>(h) * gridDim.x + b] = mx / 127.0f; const float k = 127.0f / mx;
  for (int i = 0; i < 8; i++) {
    const int tok = w * 8 + i, x = tok & 15, pos = (tok & ~15) + (x & 7) / 2 * 4 + (x & 1) + (x >> 3) * 2;  // place of this token in a row
    for (int j = 0; j < 4; j++) S[(l * 4 + j) * 64 + pos] = static_cast<char>(__float_as_int(f[i].v[j] * k + 12582912.0f) & 0xff);
  }
  __syncthreads();
  uint32_t* y = p.y + (static_cast<int64_t>(h) * gridDim.x + b) * 2048; for (int i = t; i < 2048; i += 256) y[i] = reinterpret_cast<uint32_t*>(S)[i];
}

struct FArgs { const uint2 *q, *os, *mt; const float4 *ks, *bias; uint2* y; uint32_t* yi; float* sc; int L, H, per; };
template <bool Q8> __global__ void f_kernel(FArgs p) {
  __shared__ __align__(16) char Q[T * 256], M[D * 256];
  const int t = threadIdx.x, l = t & 31, w = t >> 5, h = blockIdx.y, g = l >> 2, u = (l & 3) * 2, r8 = l & 7, mat = l >> 3;
  const uint32_t QA = __cvta_generic_to_shared(Q), MA = __cvta_generic_to_shared(M);
  for (int i = 0; i < D / 8; i++) { const int r = w * (D / 8) + i; SM2(M, sm_at(r, l >> 1) + (l & 1) * 8) = p.mt[(h * D + r) * 32 + l]; }
  float* const MX = reinterpret_cast<float*>(Q); F4 keep[Q8 ? 16 : 1]; for (auto& i : keep) i = {{0, 0, 0, 0}};
  const float4 ks = p.ks[h * 32 + l]; const int m0 = (w & 1) * 32, n0 = (w >> 1) * 32; float2 bias[4]; for (int j = 0; j < 4; j++) bias[j] = reinterpret_cast<const float2*>(p.bias)[(n0 + j * 8 + u) / 2];
  const int end = min(p.L, static_cast<int>(blockIdx.x + 1) * p.per);
  for (int base = blockIdx.x * p.per; base < end; base += T) {
    for (int i = 0; i < T / 8; i++) {
      const int r = w * (T / 8) + i, tok = base + r; uint2 a = make_uint2(0, 0);
      if (tok < p.L) {  // divide by the norm here, so softmax and division share one rounding
        F4 c = softmax(un(p.q[(static_cast<int64_t>(tok) * p.H + h) * 32 + l]));
        const float d = 1.0f / (1e-5f + wsum(c.v[0] * ks.x + c.v[1] * ks.y + c.v[2] * ks.z + c.v[3] * ks.w));
        for (int j = 0; j < 4; j++) c.v[j] *= d;
        a = pk4(c);
      }
      SM2(Q, sm_at(r, l >> 1) + (l & 1) * 8) = a;
    }
    __syncthreads();
    float acc[2][4][4] = {};
    for (int kk = 0; kk < D; kk += 16) {
      uint32_t A[2][4], B[4][2], q[4];
      for (int i = 0; i < 2; i++) ldN(QA + sm_at(m0 + i * 16 + r8 + (mat & 1) * 8, kk / 8 + (mat >> 1)), A[i]);
      for (int j = 0; j < 2; j++) { ldN(MA + sm_at(n0 + j * 16 + r8 + (mat >> 1) * 8, kk / 8 + (mat & 1)), q); B[2 * j][0] = q[0]; B[2 * j][1] = q[1]; B[2 * j + 1][0] = q[2]; B[2 * j + 1][1] = q[3]; }
      for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) mma(acc[i][j], A[i], B[j]);
    }
    __syncthreads();
    for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) for (int c = 0; c < 2; c++) {
      const int r = m0 + i * 16 + g + c * 8, n = n0 + j * 8 + u;
      SM1(Q, sm_at(r, n >> 3) + (n & 7) * 2) = pk(acc[i][j][2 * c] + bias[j].x, acc[i][j][2 * c + 1] + bias[j].y);
    }
    __syncthreads();
    for (int i = 0; i < T / 8; i++) {
      const int r = w * (T / 8) + i, tok = base + r; F4 o = {{0, 0, 0, 0}};
      if (tok < p.L) {
        const F4 a = un(SM2(Q, sm_at(r, l >> 1) + (l & 1) * 8)), b = un(p.os[(static_cast<int64_t>(h) * p.L + tok) * 32 + l]);
        for (int j = 0; j < 4; j++) o.v[j] = a.v[j] + b.v[j];
        if (!Q8) p.y[(static_cast<int64_t>(tok) * p.H + h) * 32 + l] = pk4(o);
      }
      if (Q8) { if (base & 64) keep[8 + i] = o; else keep[i] = o; }
    }
    if constexpr (Q8) if ((base & 64) || base + T >= end) {
      // rows of both rounds: warp w holds 8 of the first 64 and 8 of the second 64
      float mx = 1e-8f; for (int i = 0; i < 16; i++) for (int j = 0; j < 4; j++) mx = fmaxf(mx, fabsf(keep[i].v[j]));
      mx = wmax(mx); __syncthreads(); if (l == 0) MX[w] = mx; __syncthreads(); for (int i = 0; i < 8; i++) mx = fmaxf(mx, MX[i]);
      const int b0 = base & ~127; const float k = 128.0f / mx; if (t == 0) p.sc[static_cast<int64_t>(b0 / 128) * p.H + h] = mx / 128.0f;
      for (int i = 0; i < 16; i++) {
        uint32_t o = 0; for (int j = 0; j < 4; j++) o |= (__float_as_uint(fminf(keep[i].v[j] * k, 127.0f) + 12582912.0f) & 0xff) << (8 * j);
        const int tok = b0 + (i & 8) * 8 + w * 8 + (i & 7); if (tok < p.L) p.yi[(static_cast<int64_t>(tok) * p.H + h) * 32 + l] = o; keep[i] = {{0, 0, 0, 0}};
      }
    }
    __syncthreads();
  }
}

using X = at::Tensor;
template <class P> P* at_(const X& x) { return reinterpret_cast<P*>(x.data_ptr()); }
static void chk(const X& x) { TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kBFloat16 && x.dim() == 3 && x.size(2) == D, "need contiguous bf16 [L, H, 128] on the GPU"); }
#define GO c10::cuda::CUDAGuard guard(x.device()); const auto st = c10::cuda::getCurrentCUDAStream().stream(); const auto kF = at::kFloat;
static void done() { const auto e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e)); }
// h0, nh pick a group of heads, to keep the working memory small.
std::vector<X> k_side(X x, X v, int64_t h0, int64_t nh, int64_t parts, c10::optional<X> vb, bool v16) {
  chk(x); chk(v); GO; const int L = x.size(0), H = x.size(1); const auto o = x.options();
  X vh = at::empty({nh, v16 ? L : 0, D}, o.dtype(at::kHalf)), vv = at::empty({nh, parts, D}, o.dtype(kF)), kv = at::empty({nh, parts, D, D}, o.dtype(kF)), km = at::empty({nh, parts, D}, o.dtype(kF)), ks = at::empty_like(km);
  const int per = ((L + T - 1) / T + parts - 1) / parts * T;
  k_kernel<<<dim3(nh, parts), 256, 0, st>>>({at_<uint2>(x) + h0 * 32, at_<uint2>(v) + h0 * 32, vb ? at_<uint2>(*vb) + h0 * 32 : nullptr, v16 ? at_<uint2>(vh) : nullptr, at_<float>(kv), at_<float>(km), at_<float>(ks), at_<float>(vv), L, H, per}); done();
  return {vh, kv.sum(1), km.sum(1) / L, ks.sum(1), (vv.sum(1) / L).sqrt() + 1e-6};
}
std::vector<X> quant(X x, int64_t h0, int64_t nh, int64_t bs, c10::optional<X> mean) {
  chk(x); GO; const int L = x.size(0), H = x.size(1); const int64_t nb = (L + bs - 1) / bs; const auto o = x.options();
  X y = at::empty({nh, L, D}, o.dtype(at::kChar)), pool = at::empty({nh, nb, D}, o), sc = at::empty({nh, nb}, o.dtype(kF));
  QArgs a{at_<uint2>(x) + h0 * 32, mean ? at_<float4>(*mean) : nullptr, at_<uint32_t>(y), at_<uint2>(pool), at_<float>(sc), L, H}; const dim3 G(nb, nh);
  if (bs == 128 && !mean) q_kernel<128, false><<<G, 256, 0, st>>>(a);
  else if (bs == 64 && mean) q_kernel<64, true><<<G, 256, 0, st>>>(a);
  else TORCH_CHECK(false, "use 128 without a mean or 64 with one");
  done(); return {y, sc, pool};
}
std::vector<X> make_lut(X x, int64_t K) {
  TORCH_CHECK(x.is_contiguous() && x.scalar_type() == at::kLong && x.dim() == 3 && K <= 4096); GO; (void)kF;
  X lut = at::zeros({x.size(0), x.size(1), K}, x.options().dtype(at::kInt)), cnt = at::empty({x.size(0), x.size(1)}, x.options().dtype(at::kInt));
  lut_kernel<<<dim3(x.size(1), x.size(0)), 32, 0, st>>>({at_<int64_t>(x), at_<int>(lut), at_<int>(cnt), static_cast<int>(x.size(2)), static_cast<int>(K)}); done();
  return {lut, cnt};
}
// q8: give the result as int8 [L, H * 128] with its scales; otherwise bf16 [H, L, 128].
std::vector<X> sparse(X x, X k, X v, X lut, X cnt, X qs, X ks, bool q8) {
  GO; const int64_t nh = x.size(0), L = x.size(1), LK = k.size(1), nq = (L + 127) / 128, nk = (LK + 63) / 64;
  for (const X& i : {x, k}) TORCH_CHECK(i.is_contiguous() && i.scalar_type() == at::kChar && i.dim() == 3 && i.size(2) == D && i.size(0) == nh);
  TORCH_CHECK(v.is_contiguous() && v.scalar_type() == at::kHalf && v.size(1) == LK && lut.size(1) == nq && qs.numel() == nh * nq && ks.numel() == nh * nk && qs.scalar_type() == kF && ks.scalar_type() == kF);
  const auto o = x.options(); X y = q8 ? at::empty({L, nh * D}, o) : at::empty({nh, L, D}, o.dtype(at::kBFloat16)), sc = at::empty({q8 ? nq : 0, nh}, o.dtype(kF));
  SArgs a{at_<char>(x), at_<char>(k), at_<char>(v), at_<int>(lut), at_<int>(cnt), at_<float>(qs), at_<float>(ks), at_<uint32_t>(y), (int)L, (int)LK, (int)lut.size(2), (int)nh, 1.4426950408889634f / sqrtf((float)D), at_<float>(sc)};
  // more than 48 KB of shared memory has to be asked for once per kernel
  static const bool big = [] { for (auto f : {(const void*)s_kernel<true>, (const void*)s_kernel<false>}) cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * KB + 3 * VB); return true; }(); (void)big;
  if (q8) s_kernel<true><<<dim3(nq, nh), 256, 2 * KB + 3 * VB, st>>>(a); else s_kernel<false><<<dim3(nq, nh), 256, 2 * KB + 3 * VB, st>>>(a);
  done(); return {y, sc};
}
std::vector<X> v_int8(X x, X w, int64_t h0, int64_t nh, c10::optional<X> vb) {
  chk(x); GO; const int L = x.size(0), H = x.size(1); const int64_t nb = (L + 63) / 64; TORCH_CHECK(w.is_contiguous() && w.numel() == nh * D && w.scalar_type() == kF);
  X y = at::empty({nh, nb, D, 64}, x.options().dtype(at::kChar)), vs = at::empty({nh, nb}, x.options().dtype(kF));
  v_kernel<<<dim3(nb, nh), 256, 0, st>>>({at_<uint2>(x) + h0 * 32, vb ? at_<uint2>(*vb) + h0 * 32 : nullptr, at_<float4>(w), at_<uint32_t>(y), at_<float>(vs), L, H}); done(); return {y, vs};
}
X sparse8(X x, X k, X v, X lut, X cnt, X qs, X ks, X vs, X w) {
  GO; const int64_t nh = x.size(0), L = x.size(1), LK = k.size(1), nq = (L + 127) / 128, nk = (LK + 63) / 64;
  for (const X& i : {x, k}) TORCH_CHECK(i.is_contiguous() && i.scalar_type() == at::kChar && i.dim() == 3 && i.size(2) == D && i.size(0) == nh);
  TORCH_CHECK(v.is_contiguous() && v.scalar_type() == at::kChar && v.numel() == nh * nk * D * 64 && lut.size(1) == nq && qs.numel() == nh * nq && ks.numel() == nh * nk && vs.numel() == nh * nk && w.numel() == nh * D);
  X y = at::empty({nh, L, D}, x.options().dtype(at::kBFloat16));
  IArgs a{at_<char>(x), at_<char>(k), at_<char>(v), at_<int>(lut), at_<int>(cnt), at_<float>(qs), at_<float>(ks), at_<float>(vs), at_<float>(w), at_<uint32_t>(y), (int)L, (int)LK, (int)lut.size(2), 1.4426950408889634f / sqrtf((float)D)};
  i_kernel<<<dim3(nq, nh), 256, 2 * KB + 3 * 128 * 64, st>>>(a); done(); return y;
}
// y: bf16 [L, H, 128], or int8 of the same shape together with sc [L / 128, H].
void finish(X x, X os, X mt, X ks, X bias, X y, int64_t h0, int64_t per, c10::optional<X> sc) {
  chk(x); chk(os); chk(mt); GO; const int L = x.size(0), H = x.size(1), nh = os.size(0);
  TORCH_CHECK(ks.scalar_type() == kF && ks.is_contiguous() && bias.scalar_type() == kF && bias.numel() == D && per % 128 == 0 && y.is_contiguous() && y.numel() == x.numel());
  FArgs a{at_<uint2>(x) + h0 * 32, at_<uint2>(os), at_<uint2>(mt), at_<float4>(ks), at_<float4>(bias), nullptr, nullptr, nullptr, L, H, static_cast<int>(per)}; const dim3 G((L + per - 1) / per, nh);
  if (sc) { TORCH_CHECK(y.scalar_type() == at::kChar && sc->scalar_type() == kF && sc->is_contiguous() && sc->numel() == (L + 127) / 128 * H); a.yi = at_<uint32_t>(y) + h0 * 32; a.sc = at_<float>(*sc) + h0; f_kernel<true><<<G, 256, 0, st>>>(a); }
  else { chk(y); a.y = at_<uint2>(y) + h0 * 32; f_kernel<false><<<G, 256, 0, st>>>(a); }
  done();
}
PYBIND11_MODULE(fdn_attn, m) { namespace py = pybind11; m.def("k_side", &k_side, py::arg("k"), py::arg("v"), py::arg("h0"), py::arg("nh"), py::arg("parts") = 8, py::arg("v_bias") = py::none(), py::arg("v16") = true); m.def("v_int8", &v_int8, py::arg("v"), py::arg("w"), py::arg("h0"), py::arg("nh"), py::arg("v_bias") = py::none()); m.def("sparse8", &sparse8); m.def("quant", &quant); m.def("make_lut", &make_lut); m.def("sparse", &sparse, py::arg("q"), py::arg("k"), py::arg("v"), py::arg("lut"), py::arg("cnt"), py::arg("qs"), py::arg("ks"), py::arg("q8") = false); m.def("finish", &finish, py::arg("q"), py::arg("os"), py::arg("mt"), py::arg("ks"), py::arg("bias"), py::arg("y"), py::arg("h0"), py::arg("per") = 1024, py::arg("sc") = py::none()); }
