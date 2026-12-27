// fdn_ops: single-pass kernels for the small operations between the big multiplies of a
// Wan2.2 transformer block. Each one replaces 3 to 8 separate passes over the same data.
//
//  row_norm : optional bias, then LayerNorm*s+b, or RMSNorm*w with optional rotary embedding
//  elem     : y=bf16(y+bias) | gelu_tanh of that | x = x + that*e   (all in place)
// Data is bf16 [L, C] row-major, C % 4 == 0. Rounding of elem matches PyTorch step by step.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#define DEV __device__ __forceinline__
struct F4 { float v[4]; };
DEV float up(uint32_t h) { return __uint_as_float(h << 16); }
DEV F4 ld(const uint2* p) { const uint2 u = *p; return {{up(u.x & 0xffff), up(u.x >> 16), up(u.y & 0xffff), up(u.y >> 16)}}; }
DEV float rnd(float x) { const __nv_bfloat16 b = __float2bfloat16_rn(x); return __bfloat162float(b); }
DEV void st(uint2* p, const F4& f) {
  const __nv_bfloat162 a = __floats2bfloat162_rn(f.v[0], f.v[1]), b = __floats2bfloat162_rn(f.v[2], f.v[3]);
  *p = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}

// Sum over the 256 threads of the block. Every thread gets the result.
DEV float block_sum(float x, float* sh) {
  for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(~0u, x, d);
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = x;
  __syncthreads();
  float s = 0; for (int i = 0; i < 8; i++) s += sh[i];
  __syncthreads();
  return s;
}

struct RowArgs { const uint2* x; uint2* y; const uint16_t* bias; const float *s, *b, *cs, *sn; int C, hd; float eps; };
// One row per block; thread t owns the 4-wide columns t, t+256, ...
template <bool LN, bool ROPE>
__global__ void row_kernel(RowArgs p) {
  __shared__ float sh[8];
  constexpr int N = 5;  // 5 * 256 * 4 = 5120 columns
  const int t = threadIdx.x, row = blockIdx.x, nv = p.C / 4;
  const uint2* x = p.x + static_cast<int64_t>(row) * nv;
  F4 f[N]; float sum = 0;
  for (int i = 0; i < N; i++) {
    const int v = i * 256 + t;
    f[i] = ld(x + v);
    if (p.bias) { const F4 b = ld(reinterpret_cast<const uint2*>(p.bias) + v); for (int j = 0; j < 4; j++) f[i].v[j] = rnd(f[i].v[j] + b.v[j]); }
    for (int j = 0; j < 4; j++) sum += LN ? f[i].v[j] : f[i].v[j] * f[i].v[j];
  }
  sum = block_sum(sum, sh);
  float mean = 0, var = sum / p.C;
  if (LN) {
    mean = sum / p.C; float q = 0;
    for (int i = 0; i < N; i++) for (int j = 0; j < 4; j++) { const float d = f[i].v[j] - mean; q += d * d; }
    var = block_sum(q, sh) / p.C;
  }
  const float rstd = 1.0f / sqrtf(var + p.eps);
  uint2* y = p.y + static_cast<int64_t>(row) * nv;
  for (int i = 0; i < N; i++) {
    const int v = i * 256 + t; const float4 s = reinterpret_cast<const float4*>(p.s)[v];
    F4 o = f[i];
    o.v[0] = (o.v[0] - mean) * rstd * s.x; o.v[1] = (o.v[1] - mean) * rstd * s.y;
    o.v[2] = (o.v[2] - mean) * rstd * s.z; o.v[3] = (o.v[3] - mean) * rstd * s.w;
    if (LN) { const float4 b = reinterpret_cast<const float4*>(p.b)[v]; o.v[0] += b.x; o.v[1] += b.y; o.v[2] += b.z; o.v[3] += b.w; }
    if (ROPE) {
      const int64_t q = static_cast<int64_t>(row) * (p.hd / 4) + v % (p.hd / 4);
      const float2 c = reinterpret_cast<const float2*>(p.cs)[q], n = reinterpret_cast<const float2*>(p.sn)[q];
      const F4 a = o;
      o.v[0] = a.v[0] * c.x - a.v[1] * n.x; o.v[1] = a.v[0] * n.x + a.v[1] * c.x;
      o.v[2] = a.v[2] * c.y - a.v[3] * n.y; o.v[3] = a.v[2] * n.y + a.v[3] * c.y;
    }
    st(y + v, o);
  }
}

struct ElemArgs { uint2 *x, *y; const uint2* bias; const float4* e; int L, nv; };
constexpr int ROWS = 8;
template <int MODE>  // 0 bias, 1 bias + gelu_tanh, 2 x += (y + bias) * e
__global__ void elem_kernel(ElemArgs p) {
  const int r0 = blockIdx.x * ROWS;
  for (int v = threadIdx.x; v < p.nv; v += 256) {
    const F4 b = ld(p.bias + v); float e[4] = {1, 1, 1, 1};
    if (MODE == 2 && p.e) { const float4 q = p.e[v]; e[0] = rnd(q.x); e[1] = rnd(q.y); e[2] = rnd(q.z); e[3] = rnd(q.w); }
    for (int r = r0; r < r0 + ROWS && r < p.L; r++) {
      const int64_t i = static_cast<int64_t>(r) * p.nv + v;
      F4 y = ld(p.y + i);
      for (int j = 0; j < 4; j++) y.v[j] = y.v[j] + b.v[j];
      if (MODE == 1) for (int j = 0; j < 4; j++) {
        const float a = rnd(y.v[j]); y.v[j] = 0.5f * a * (1.0f + tanhf(0.7978845608028654f * (a + 0.044715f * (a * a * a))));
      }
      if (MODE == 2) {
        const F4 x = ld(p.x + i);
        for (int j = 0; j < 4; j++) y.v[j] = x.v[j] + rnd(__fmul_rn(rnd(y.v[j]), e[j]));
        st(p.x + i, y);
      } else st(p.y + i, y);
    }
  }
}

namespace {
using T = at::Tensor; using O = c10::optional<at::Tensor>;
cudaStream_t stream(const T& t) { return c10::cuda::getCurrentCUDAStream(t.device().index()).stream(); }
void bf(const T& t) { TORCH_CHECK(t.is_cuda() && t.dim() == 2 && t.is_contiguous() && t.scalar_type() == at::kBFloat16, "fdn_ops: need a contiguous 2-D bf16 cuda tensor"); }
void vec(const T& t, int64_t n, at::ScalarType s) { TORCH_CHECK(t.is_cuda() && t.numel() == n && t.is_contiguous() && t.scalar_type() == s, "fdn_ops: bad vector argument"); }
template <class A, class K> void go(K k, const A& a, int64_t blocks, cudaStream_t s) {
  k(dim3(static_cast<unsigned>(blocks)), dim3(256), 0, s, a); TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fdn_ops: launch failed"); }

void row_norm(const T& x, const T& y, const std::string& kind, const T& s, const O& b, const O& bias, const O& cs, const O& sn, double eps) {
  bf(x); bf(y); const int64_t L = x.size(0), C = x.size(1); TORCH_CHECK(C == 5120 && y.size(0) == L && y.size(1) == C, "fdn_ops: row_norm needs 5120 columns");
  vec(s, C, at::kFloat); const c10::DeviceGuard g(x.device()); RowArgs p{};
  p.x = static_cast<const uint2*>(x.data_ptr()); p.y = static_cast<uint2*>(y.data_ptr()); p.s = s.data_ptr<float>(); p.C = C; p.eps = eps;
  if (bias) { vec(*bias, C, at::kBFloat16); p.bias = static_cast<const uint16_t*>(bias->data_ptr()); }
  if (kind == "layer") { TORCH_CHECK(b, "layer needs b"); vec(*b, C, at::kFloat); p.b = b->data_ptr<float>();
    go([](dim3 g, dim3 t, size_t z, cudaStream_t s, RowArgs a) { row_kernel<true, false><<<g, t, z, s>>>(a); }, p, L, stream(x)); return; }
  TORCH_CHECK(kind == "rms", "kind must be layer or rms");
  if (cs) { p.hd = 2 * cs->size(1); TORCH_CHECK(p.hd % 4 == 0 && C % p.hd == 0, "fdn_ops: head size"); vec(*cs, L * p.hd / 2, at::kFloat); vec(*sn, L * p.hd / 2, at::kFloat);
    p.cs = cs->data_ptr<float>(); p.sn = sn->data_ptr<float>();
    go([](dim3 g, dim3 t, size_t z, cudaStream_t s, RowArgs a) { row_kernel<false, true><<<g, t, z, s>>>(a); }, p, L, stream(x)); }
  else go([](dim3 g, dim3 t, size_t z, cudaStream_t s, RowArgs a) { row_kernel<false, false><<<g, t, z, s>>>(a); }, p, L, stream(x));
}
void elem(const std::string& kind, const T& y, const T& bias, const O& x, const O& e) {
  bf(y); const int64_t L = y.size(0), C = y.size(1); TORCH_CHECK(C % 4 == 0, "fdn_ops: columns"); vec(bias, C, at::kBFloat16);
  const c10::DeviceGuard g(y.device()); ElemArgs p{}; p.y = static_cast<uint2*>(y.data_ptr()); p.bias = static_cast<const uint2*>(bias.data_ptr()); p.L = L; p.nv = C / 4;
  const int64_t n = (L + ROWS - 1) / ROWS; const auto s = stream(y);
  if (kind == "bias") go([](dim3 g, dim3 t, size_t z, cudaStream_t s, ElemArgs a) { elem_kernel<0><<<g, t, z, s>>>(a); }, p, n, s);
  else if (kind == "gelu") go([](dim3 g, dim3 t, size_t z, cudaStream_t s, ElemArgs a) { elem_kernel<1><<<g, t, z, s>>>(a); }, p, n, s);
  else { TORCH_CHECK(kind == "add" && x, "kind must be bias, gelu or add"); bf(*x); TORCH_CHECK(x->size(0) == L && x->size(1) == C, "fdn_ops: x shape"); p.x = static_cast<uint2*>(x->data_ptr());
    if (e) { vec(*e, C, at::kFloat); p.e = static_cast<const float4*>(e->data_ptr()); }
    go([](dim3 g, dim3 t, size_t z, cudaStream_t s, ElemArgs a) { elem_kernel<2><<<g, t, z, s>>>(a); }, p, n, s); }
}
}  // namespace
PYBIND11_MODULE(fdn_ops, m) {
  namespace py = pybind11;
  m.def("row_norm", &row_norm, py::arg("x"), py::arg("y"), py::arg("kind"), py::arg("s"), py::arg("b") = py::none(), py::arg("bias") = py::none(), py::arg("cos") = py::none(), py::arg("sin") = py::none(), py::arg("eps") = 1e-6);
  m.def("elem", &elem, py::arg("kind"), py::arg("y"), py::arg("bias"), py::arg("x") = py::none(), py::arg("e") = py::none());
}
