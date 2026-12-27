// fdn_small: the steps between the big multiplies of a Wan2.2 block, merged with the int8 rounding that always follows them.
//  add_stats  : x = x + (y + bias) * e, and the mean and 1/deviation of every new row, for the norm that comes next
//  row_stats  : the same two numbers for rows that are already there
//  norm_quant : (x - mean) / deviation * s + b, straight to int8 with one scale per 128 x 128 block
//  act_quant  : y + bias, or gelu(y + bias), straight to int8
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#define DEV __device__ __forceinline__
struct F4 { float v[4]; };
DEV float up(uint32_t h) { return __uint_as_float(h << 16); }
DEV F4 ld(const uint2* p) { const uint2 u = *p; return {{up(u.x & 0xffff), up(u.x >> 16), up(u.y & 0xffff), up(u.y >> 16)}}; }
DEV float rnd(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
DEV uint32_t pk(float a, float b) { const __nv_bfloat162 p = __floats2bfloat162_rn(a, b); return *reinterpret_cast<const uint32_t*>(&p); }
constexpr int R = 8;  // rows per block in add_stats

struct AArgs { uint2* x; const uint2 *y, *bias; const float4* e; float2* st; int L, nv; float eps; };
template <bool ADD> __global__ void add_kernel(AArgs p) {
  __shared__ float2 sh[8][R]; const int r0 = blockIdx.x * R, l = threadIdx.x & 31, w = threadIdx.x >> 5; float a[R] = {}, q[R] = {};
  for (int v = threadIdx.x; v < p.nv; v += 256) {
    F4 b; float e[4] = {1, 1, 1, 1};
    if (ADD) { b = ld(p.bias + v); if (p.e) { const float4 c = p.e[v]; e[0] = rnd(c.x); e[1] = rnd(c.y); e[2] = rnd(c.z); e[3] = rnd(c.w); } }
    for (int r = 0; r < R && r0 + r < p.L; r++) {
      const int64_t i = static_cast<int64_t>(r0 + r) * p.nv + v; F4 x = ld(p.x + i);
      if (ADD) { const F4 y = ld(p.y + i); for (int j = 0; j < 4; j++) x.v[j] = rnd(x.v[j] + rnd(rnd(y.v[j] + b.v[j]) * e[j])); p.x[i] = make_uint2(pk(x.v[0], x.v[1]), pk(x.v[2], x.v[3])); }
      for (int j = 0; j < 4; j++) { a[r] += x.v[j]; q[r] += x.v[j] * x.v[j]; }
    }
  }
  for (int r = 0; r < R; r++) { for (int d = 16; d; d >>= 1) { a[r] += __shfl_xor_sync(~0u, a[r], d); q[r] += __shfl_xor_sync(~0u, q[r], d); } if (l == 0) sh[w][r] = make_float2(a[r], q[r]); }
  __syncthreads();
  if (threadIdx.x < R && r0 + threadIdx.x < p.L) {
    float s = 0, z = 0; for (int i = 0; i < 8; i++) { s += sh[i][threadIdx.x].x; z += sh[i][threadIdx.x].y; }
    const float C = 4.0f * p.nv, m = s / C; p.st[r0 + threadIdx.x] = make_float2(m, 1.0f / sqrtf(fmaxf(z / C - m * m, 0.0f) + p.eps));
  }
}

struct QArgs { const uint2 *x, *bias; const float2* st; const float4 *s, *b; uint32_t* y; float* sc; int L, nv; };
template <int MODE> __global__ void quant_kernel(QArgs p) {  // 0 norm, 1 bias, 2 bias + gelu. One 128 x 128 block; 16 rows per warp, 4 columns per thread
  __shared__ float M[8]; const int l = threadIdx.x & 31, w = threadIdx.x >> 5, col = blockIdx.x * 32 + l, r0 = blockIdx.y * 128 + w * 16;
  F4 f[16], b; float4 s, c; if (MODE == 0) { s = p.s[col]; c = p.b[col]; } else b = ld(p.bias + col);
  float mx = 1e-8f; const int n = max(0, min(16, p.L - r0));
  #pragma unroll
  for (int i = 0; i < 16; i++) { f[i] = {{0, 0, 0, 0}}; if (i < n) f[i] = ld(p.x + static_cast<int64_t>(r0 + i) * p.nv + col); }
  #pragma unroll
  for (int i = 0; i < 16; i++) if (i < n) {
    F4& o = f[i];
    if (MODE == 0) { const float2 t = p.st[r0 + i]; o.v[0] = (o.v[0] - t.x) * t.y * s.x + c.x; o.v[1] = (o.v[1] - t.x) * t.y * s.y + c.y; o.v[2] = (o.v[2] - t.x) * t.y * s.z + c.z; o.v[3] = (o.v[3] - t.x) * t.y * s.w + c.w; }
    else for (int j = 0; j < 4; j++) { o.v[j] += b.v[j]; if (MODE == 2) { const float a = o.v[j]; o.v[j] = 0.5f * a * (1.0f + tanhf(0.7978845608028654f * (a + 0.044715f * (a * a * a)))); } }
    for (int j = 0; j < 4; j++) mx = fmaxf(mx, fabsf(o.v[j]));
  }
  for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, d));
  if (l == 0) M[w] = mx; __syncthreads(); for (int i = 0; i < 8; i++) mx = fmaxf(mx, M[i]);
  if (threadIdx.x == 0) p.sc[static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x] = mx / 128.0f;
  const float k = 128.0f / mx;
  #pragma unroll
  for (int i = 0; i < 16; i++) if (i < n) {  // adding 1.5 * 2^23 rounds to the nearest integer and leaves it in the low bits
    uint32_t o = 0; for (int j = 0; j < 4; j++) o |= (__float_as_uint(fminf(f[i].v[j] * k, 127.0f) + 12582912.0f) & 0xff) << (8 * j);
    p.y[static_cast<int64_t>(r0 + i) * p.nv + col] = o;
  }
}

using X = at::Tensor; using O = c10::optional<X>;
template <class P> P* at_(const X& x) { return reinterpret_cast<P*>(x.data_ptr()); }
static void bf(const X& x) { TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.scalar_type() == at::kBFloat16 && x.size(1) % 128 == 0, "need contiguous bf16 [L, C] on the GPU, C a multiple of 128"); }
static void vec(const X& x, int64_t n, at::ScalarType s) { TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.numel() == n && x.scalar_type() == s, "bad vector"); }
#define GO c10::cuda::CUDAGuard guard(x.device()); const auto st = c10::cuda::getCurrentCUDAStream().stream(); const int64_t L = x.size(0), C = x.size(1); const auto kF = at::kFloat;
static void done() { const auto e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e)); }
X row_stats(X x, double eps) {
  bf(x); GO; X s = at::empty({L, 2}, x.options().dtype(kF)); AArgs a{at_<uint2>(x), nullptr, nullptr, nullptr, at_<float2>(s), (int)L, (int)C / 4, (float)eps};
  add_kernel<false><<<(L + R - 1) / R, 256, 0, st>>>(a); done(); return s;
}
X add_stats(X x, X y, X bias, O e, double eps) {
  bf(x); bf(y); GO; vec(bias, C, at::kBFloat16); if (e) vec(*e, C, kF); TORCH_CHECK(y.size(0) == L && y.size(1) == C);
  X s = at::empty({L, 2}, x.options().dtype(kF)); AArgs a{at_<uint2>(x), at_<uint2>(y), at_<uint2>(bias), e ? at_<float4>(*e) : nullptr, at_<float2>(s), (int)L, (int)C / 4, (float)eps};
  add_kernel<true><<<(L + R - 1) / R, 256, 0, st>>>(a); done(); return s;
}
static std::vector<X> out(const X& x) { return {at::empty(x.sizes(), x.options().dtype(at::kChar)), at::empty({(x.size(0) + 127) / 128, x.size(1) / 128}, x.options().dtype(at::kFloat))}; }
std::vector<X> norm_quant(X x, X stats, X s, X b) {
  bf(x); GO; vec(stats, 2 * L, kF); vec(s, C, kF); vec(b, C, kF); auto o = out(x);
  QArgs a{at_<uint2>(x), nullptr, at_<float2>(stats), at_<float4>(s), at_<float4>(b), at_<uint32_t>(o[0]), at_<float>(o[1]), (int)L, (int)C / 4};
  quant_kernel<0><<<dim3(C / 128, (L + 127) / 128), 256, 0, st>>>(a); done(); return o;
}
std::vector<X> act_quant(X x, X bias, bool gelu) {
  bf(x); GO; (void)kF; vec(bias, C, at::kBFloat16); auto o = out(x); const dim3 G(C / 128, (L + 127) / 128);
  QArgs a{at_<uint2>(x), at_<uint2>(bias), nullptr, nullptr, nullptr, at_<uint32_t>(o[0]), at_<float>(o[1]), (int)L, (int)C / 4};
  if (gelu) quant_kernel<2><<<G, 256, 0, st>>>(a); else quant_kernel<1><<<G, 256, 0, st>>>(a);
  done(); return o;
}
PYBIND11_MODULE(fdn_small, m) { m.def("row_stats", &row_stats); m.def("add_stats", &add_stats); m.def("norm_quant", &norm_quant); m.def("act_quant", &act_quant); }
