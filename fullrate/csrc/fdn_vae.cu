// fdn_vae: single-pass kernels for the small operations between the convolutions of the Wan video VAE.
//  norm_act : y = silu(x / |x| * s), |x| over the channels of each pixel (silu optional). Replaces 7 passes.
//  up2      : nearest 2x enlarging, and splitting 2C channels into two frames, in one pass. Replaces 4 passes.
// Data is bf16, channels last: [pixels, C]. Rounds once at the end, where the original rounds after every pass.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#define DEV __device__ __forceinline__
DEV float up(uint32_t h) { return __uint_as_float(h << 16); }
DEV uint32_t pack(float a, float b) { const __nv_bfloat162 r = __floats2bfloat162_rn(a, b); return *reinterpret_cast<const uint32_t*>(&r); }

struct NormArgs { const uint2* x; uint2* y; const float4* s; int64_t n; int nv; };
// One warp per pixel, 8 pixels per block; a lane owns the 4-wide channel groups l, l+32, ...
template <bool SILU>
__global__ void norm_kernel(NormArgs p) {
  const int lane = threadIdx.x & 31;
  const int64_t px = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (px >= p.n) return;
  const uint2* x = p.x + px * p.nv; uint2* y = p.y + px * p.nv;
  uint2 in[4]; float sum = 0;
  for (int i = 0, v = lane; v < p.nv; i++, v += 32) {
    const uint2 u = in[i] = x[v];
    const float a = up(u.x & 0xffff), b = up(u.x >> 16), c = up(u.y & 0xffff), d = up(u.y >> 16);
    sum += a * a + b * b + c * c + d * d;
  }
  for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(~0u, sum, d);
  const float k = 1.0f / fmaxf(sqrtf(sum), 1e-12f);
  for (int i = 0, v = lane; v < p.nv; i++, v += 32) {
    const uint2 u = in[i]; const float4 s = p.s[v];
    float f[4] = {up(u.x & 0xffff) * k * s.x, up(u.x >> 16) * k * s.y, up(u.y & 0xffff) * k * s.z, up(u.y >> 16) * k * s.w};
    if (SILU) for (int j = 0; j < 4; j++) f[j] = f[j] / (1.0f + __expf(-f[j]));
    y[v] = make_uint2(pack(f[0], f[1]), pack(f[2], f[3]));
  }
}

struct UpArgs { const uint4* x; uint4* y; int T, H, W, nv, two; };  // nv: 8-wide groups per output pixel
__global__ void up_kernel(UpArgs p) {
  const int64_t px = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5), hw = static_cast<int64_t>(p.H) * p.W;
  if (px >= hw * p.T) return;
  const int t = px / hw, r = px % hw, h = r / p.W, w = r % p.W, row = 2 * p.W * p.nv;
  for (int k = 0; k <= p.two; k++) {
    const uint4* x = p.x + (px * (1 + p.two) + k) * p.nv;
    uint4* y = p.y + ((static_cast<int64_t>(t) * (1 + p.two) + k) * 4 * hw + static_cast<int64_t>(2 * h) * 2 * p.W + 2 * w) * p.nv;
    for (int v = threadIdx.x & 31; v < p.nv; v += 32) { const uint4 u = x[v]; y[v] = u; y[p.nv + v] = u; y[row + v] = u; y[row + p.nv + v] = u; }
  }
}

namespace {
using T = at::Tensor;
cudaStream_t stream(const T& t) { return c10::cuda::getCurrentCUDAStream(t.device().index()).stream(); }
void ok(const T& t) { TORCH_CHECK(t.is_cuda() && t.dim() == 4 && t.is_contiguous() && t.scalar_type() == at::kBFloat16, "fdn_vae: need a contiguous [T,H,W,C] bf16 cuda tensor"); }
void norm_act(const T& x, const T& y, const T& s, bool silu) {
  ok(x); ok(y); const int64_t C = x.size(3); TORCH_CHECK(x.sizes() == y.sizes() && C % 4 == 0 && C <= 512, "fdn_vae: norm_act shape");
  TORCH_CHECK(s.is_cuda() && s.numel() == C && s.is_contiguous() && s.scalar_type() == at::kFloat, "fdn_vae: s must be C floats");
  const c10::DeviceGuard g(x.device());
  const NormArgs a{static_cast<const uint2*>(x.data_ptr()), static_cast<uint2*>(y.data_ptr()), static_cast<const float4*>(s.data_ptr()), x.numel() / C, static_cast<int>(C / 4)};
  const dim3 n(static_cast<unsigned>((a.n + 7) / 8)), b(256);
  if (silu) norm_kernel<true><<<n, b, 0, stream(x)>>>(a); else norm_kernel<false><<<n, b, 0, stream(x)>>>(a);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fdn_vae: launch failed");
}
void up2(const T& x, const T& y) {
  ok(x); ok(y); const int64_t C = y.size(3), two = x.size(3) == 2 * C;
  TORCH_CHECK(C % 8 == 0 && x.size(3) == C * (1 + two) && y.size(0) == x.size(0) * (1 + two) && y.size(1) == 2 * x.size(1) && y.size(2) == 2 * x.size(2), "fdn_vae: up2 shape");
  const c10::DeviceGuard g(x.device());
  const UpArgs a{static_cast<const uint4*>(x.data_ptr()), static_cast<uint4*>(y.data_ptr()), static_cast<int>(x.size(0)), static_cast<int>(x.size(1)), static_cast<int>(x.size(2)), static_cast<int>(C / 8), static_cast<int>(two)};
  up_kernel<<<dim3(static_cast<unsigned>((x.size(0) * x.size(1) * x.size(2) + 7) / 8)), dim3(256), 0, stream(x)>>>(a);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fdn_vae: launch failed");
}
}  // namespace
PYBIND11_MODULE(fdn_vae, m) { m.def("norm_act", &norm_act); m.def("up2", &up2); }
