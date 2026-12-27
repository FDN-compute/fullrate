// fdn_conv: KTx3x3 convolution on tensor cores for channels-last video, written for the RTX 3090 (GA102).
// Why it can beat the usual bf16 path: GA102's tensor cores run fp16 products with an fp16 running sum twice as fast as anything
// with an fp32 running sum. So we sum in fp16 for one short stretch (9 pixels x 16 channels), then add that to an fp32 total.
// One block makes 16x16 pixels x 96 channels of one frame. Input pixels are staged once in shared memory and re-read for all 9 shifts.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#define UNROLL _Pragma("unroll")
#define DEV __device__ __forceinline__
constexpr int TILE = 16, HALO = TILE + 2, PX = HALO * HALO, NB = 96, NJ = NB / 8;  // NJ: 8-wide output groups

struct Args { const uint4* x; const uint4* w; const float* bias; const uint16_t* add; uint16_t* y; int H, W, C16, N; int64_t frame; };
DEV void mma(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
               : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV float unhalf(uint32_t v, int hi) { return __half2float(*reinterpret_cast<const __half*>(reinterpret_cast<const char*>(&v) + 2 * hi)); }

template <int KT, bool FP16OUT>
__global__ __launch_bounds__(256, 1) void conv_kernel(Args p) {
  __shared__ uint4 sm[2][PX * 2];  // 16 channels of every pixel in the tile and its 1-pixel border
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const int tw = blockIdx.x * TILE, tiles = (p.H + TILE - 1) / TILE, t = blockIdx.y / tiles, th = (blockIdx.y % tiles) * TILE, nc = blockIdx.z;
  const int phases = KT * p.C16;
  float acc[2][NJ][4]; uint32_t part[2][NJ][2];
  UNROLL for (int m = 0; m < 2; m++) UNROLL for (int j = 0; j < NJ; j++) { part[m][j][0] = part[m][j][1] = 0; UNROLL for (int i = 0; i < 4; i++) acc[m][j][i] = 0.f; }
  auto fetch = [&](int f, uint4* r) {  // this thread's share of phase f, from the card's memory to registers
    const int dt = f / p.C16, c = f % p.C16;
    UNROLL for (int i = 0; i < 3; i++) {
      const int e = threadIdx.x + 256 * i; r[i] = make_uint4(0, 0, 0, 0); if (e >= PX * 2) continue;
      const int px = e >> 1, h = th + px / HALO - 1, w = tw + px % HALO - 1;
      if (h >= 0 && h < p.H && w >= 0 && w < p.W) r[i] = p.x[((t + dt) * p.frame + static_cast<int64_t>(h) * p.W + w) * (2 * p.C16) + 2 * c + (e & 1)];
    }
  };
  auto stage = [&](int b, const uint4* r) { UNROLL for (int i = 0; i < 3; i++) { const int e = threadIdx.x + 256 * i; if (e < PX * 2) sm[b][e] = r[i]; } };
  uint4 r[3]; fetch(0, r); stage(0, r); __syncthreads();
  const uint4* w = p.w + static_cast<int64_t>(nc) * phases * 9 * (NJ / 2) * 32 + lane;
  for (int f = 0; f < phases; f++) {
    if (f + 1 < phases) fetch(f + 1, r);
    const uint32_t* s = reinterpret_cast<const uint32_t*>(sm[f & 1]);
    for (int o = 0; o < 9; o++, w += (NJ / 2) * 32) {
      uint32_t a[2][4];
      UNROLL for (int m = 0; m < 2; m++) {
        const uint32_t* u = s + ((2 * warp + m + o / 3) * HALO + g + o % 3) * 8 + q;
        a[m][0] = u[0]; a[m][1] = u[64]; a[m][2] = u[4]; a[m][3] = u[68];
      }
      UNROLL for (int j = 0; j < NJ; j += 2) {
        const uint4 b = w[(j / 2) * 32];
        UNROLL for (int m = 0; m < 2; m++) { mma(part[m][j], a[m], b.x, b.y); mma(part[m][j + 1], a[m], b.z, b.w); }
      }
    }
    UNROLL for (int m = 0; m < 2; m++) UNROLL for (int j = 0; j < NJ; j++) {
      acc[m][j][0] += unhalf(part[m][j][0], 0); acc[m][j][1] += unhalf(part[m][j][0], 1); acc[m][j][2] += unhalf(part[m][j][1], 0); acc[m][j][3] += unhalf(part[m][j][1], 1);
      part[m][j][0] = part[m][j][1] = 0;
    }
    if (f + 1 < phases) { stage((f + 1) & 1, r); __syncthreads(); }
  }
  UNROLL for (int m = 0; m < 2; m++) UNROLL for (int k = 0; k < 2; k++) {
    const int h = th + 2 * warp + m, ww = tw + g + 8 * k; if (h >= p.H || ww >= p.W) continue;
    const int64_t at = ((t * p.frame + static_cast<int64_t>(h) * p.W + ww) * p.N + nc * NB) + 2 * q;
    UNROLL for (int j = 0; j < NJ; j++) {
      const int64_t i = at + 8 * j; float v[2] = {acc[m][j][2 * k] + p.bias[nc * NB + 8 * j + 2 * q], acc[m][j][2 * k + 1] + p.bias[nc * NB + 8 * j + 2 * q + 1]};
      if (p.add) { const uint32_t d = *reinterpret_cast<const uint32_t*>(p.add + i); if (FP16OUT) { v[0] += unhalf(d, 0); v[1] += unhalf(d, 1); } else { v[0] += __uint_as_float(d << 16); v[1] += __uint_as_float(d & 0xffff0000u); } }
      if (FP16OUT) *reinterpret_cast<__half2*>(p.y + i) = __floats2half2_rn(v[0], v[1]); else *reinterpret_cast<__nv_bfloat162*>(p.y + i) = __floats2bfloat162_rn(v[0], v[1]);
    }
  }
}

// The same 3x3x3 convolution with a third fewer products: Winograd F(2,3) over time. Four input frames are mixed into four sums, each meets
// its own mixed weights, and the four results give two output frames. One block makes 2 frames x 8x8 pixels x 96 channels; two warps per sum.
constexpr int WT = 8, WH = WT + 2, WP = WH * WH, RJ = 6, RP = RJ * 4;  // RJ: 8-wide output groups finished per round
DEV uint32_t hsub(uint32_t a, uint32_t b) { __half2 r = __hsub2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b)); return *reinterpret_cast<uint32_t*>(&r); }
DEV uint32_t hadd(uint32_t a, uint32_t b) { __half2 r = __hadd2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b)); return *reinterpret_cast<uint32_t*>(&r); }
DEV uint4 sub4(uint4 a, uint4 b) { return make_uint4(hsub(a.x, b.x), hsub(a.y, b.y), hsub(a.z, b.z), hsub(a.w, b.w)); }
DEV uint4 add4(uint4 a, uint4 b) { return make_uint4(hadd(a.x, b.x), hadd(a.y, b.y), hadd(a.z, b.z), hadd(a.w, b.w)); }
__global__ __launch_bounds__(256, 1) void wino_kernel(Args p) {
  __shared__ uint4 mem[RJ * 512 > WP * 16 ? RJ * 512 : WP * 16]; uint4(*sm)[4][WP * 2] = reinterpret_cast<uint4(*)[4][WP * 2]>(mem);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3, fr = warp >> 1;
  const int tw = blockIdx.x * WT, tiles = (p.H + WT - 1) / WT, t = 2 * (blockIdx.y / tiles), th = (blockIdx.y % tiles) * WT, nc = blockIdx.z;
  float acc[2][NJ][4]; uint32_t part[2][NJ][2];
  UNROLL for (int m = 0; m < 2; m++) UNROLL for (int j = 0; j < NJ; j++) { part[m][j][0] = part[m][j][1] = 0; UNROLL for (int i = 0; i < 4; i++) acc[m][j][i] = 0.f; }
  const int e = threadIdx.x, px = e >> 1, ih = th + px / WH - 1, iw = tw + px % WH - 1; const bool in = ih >= 0 && ih < p.H && iw >= 0 && iw < p.W && e < WP * 2;
  auto fetch = [&](int c, uint4* r) { UNROLL for (int i = 0; i < 4; i++) r[i] = in ? p.x[((t + i) * p.frame + static_cast<int64_t>(ih) * p.W + iw) * (2 * p.C16) + 2 * c + (e & 1)] : make_uint4(0, 0, 0, 0); };
  auto stage = [&](int b, const uint4* r) { if (e < WP * 2) { sm[b][0][e] = sub4(r[0], r[2]); sm[b][1][e] = add4(r[1], r[2]); sm[b][2][e] = sub4(r[2], r[1]); sm[b][3][e] = sub4(r[1], r[3]); } };
  uint4 r[4]; fetch(0, r); stage(0, r); __syncthreads();
  const uint4* w = p.w + (static_cast<int64_t>(nc) * 4 + fr) * p.C16 * 9 * (NJ / 2) * 32 + lane;
  for (int c = 0; c < p.C16; c++) {
    if (c + 1 < p.C16) fetch(c + 1, r);
    const uint32_t* s = reinterpret_cast<const uint32_t*>(sm[c & 1][fr]);
    for (int o = 0; o < 9; o++, w += (NJ / 2) * 32) {
      uint32_t a[2][4];
      UNROLL for (int m = 0; m < 2; m++) { const uint32_t* u = s + (((warp & 1) * 4 + 2 * m + o / 3) * WH + g + o % 3) * 8 + q; a[m][0] = u[0]; a[m][1] = u[8 * WH]; a[m][2] = u[4]; a[m][3] = u[8 * WH + 4]; }
      UNROLL for (int j = 0; j < NJ; j += 2) { const uint4 b = w[(j / 2) * 32]; UNROLL for (int m = 0; m < 2; m++) { mma(part[m][j], a[m], b.x, b.y); mma(part[m][j + 1], a[m], b.z, b.w); } }
    }
    UNROLL for (int m = 0; m < 2; m++) UNROLL for (int j = 0; j < NJ; j++) {
      acc[m][j][0] += unhalf(part[m][j][0], 0); acc[m][j][1] += unhalf(part[m][j][0], 1); acc[m][j][2] += unhalf(part[m][j][1], 0); acc[m][j][3] += unhalf(part[m][j][1], 1);
      part[m][j][0] = part[m][j][1] = 0;
    }
    if (c + 1 < p.C16) { stage((c + 1) & 1, r); __syncthreads(); }
  }
  float2* z = reinterpret_cast<float2*>(mem);  // [sum][pixel][pairs of channels]
  __syncthreads();
  UNROLL for (int k = 0; k < NJ / RJ; k++) {
    if (k) __syncthreads();
    UNROLL for (int m = 0; m < 2; m++) UNROLL for (int j = 0; j < RJ; j++) UNROLL for (int i = 0; i < 2; i++)
      z[(fr * 64 + ((warp & 1) * 4 + 2 * m + i) * 8 + g) * RP + j * 4 + q] = make_float2(acc[m][RJ * k + j][2 * i], acc[m][RJ * k + j][2 * i + 1]);
    __syncthreads();
    // threads walk pixels first, so each finished pixel row is written as whole 16-byte groups
    constexpr int L = RJ / 2; uint32_t u[L][2][2]; const int at = e >> 2, n0 = (e & 3) * 2;  // pixel, and pair of 16-byte groups' lane
    const int h = th + at / 8, ww = tw + at % 8; const bool on = h < p.H && ww < p.W; const int o0 = nc * NB + k * RP * 2; const int64_t row = (static_cast<int64_t>(h) * p.W + ww) * p.N + o0;
    if (p.add && on) UNROLL for (int l = 0; l < L; l++) UNROLL for (int f = 0; f < 2; f++) { const uint2 d = *reinterpret_cast<const uint2*>(p.add + (t + f) * p.frame * p.N + row + 16 * l + 2 * n0); u[l][f][0] = d.x; u[l][f][1] = d.y; }
    if (on) UNROLL for (int l = 0; l < L; l++) {
      uint32_t out[2][2];
      UNROLL for (int i = 0; i < 2; i++) {
        const int v = at * RP + l * 8 + n0 + i, o = o0 + 16 * l + 2 * (n0 + i); const float2 a = z[v], b = z[64 * RP + v], c = z[128 * RP + v], d = z[192 * RP + v]; const float b0 = p.bias[o], b1 = p.bias[o + 1];
        float y[2][2] = {{a.x + b.x + c.x + b0, a.y + b.y + c.y + b1}, {b.x - c.x - d.x + b0, b.y - c.y - d.y + b1}};
        UNROLL for (int f = 0; f < 2; f++) { if (p.add) { y[f][0] += unhalf(u[l][f][i], 0); y[f][1] += unhalf(u[l][f][i], 1); } const __half2 x = __floats2half2_rn(y[f][0], y[f][1]); out[f][i] = *reinterpret_cast<const uint32_t*>(&x); }
      }
      UNROLL for (int f = 0; f < 2; f++) *reinterpret_cast<uint2*>(p.y + (t + f) * p.frame * p.N + row + 16 * l + 2 * n0) = make_uint2(out[f][0], out[f][1]);
    }
  }
}

// y = silu(x / |x| * s) for fp16 data, |x| over the channels of each pixel (silu optional). One warp per pixel, 8 pixels per block.
struct NormArgs { const uint2* x; uint2* y; const float4* s; int64_t n; int nv; };
template <bool SILU>
__global__ void norm_kernel(NormArgs p) {
  const int lane = threadIdx.x & 31; const int64_t px = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (px >= p.n) return;
  const uint2* x = p.x + px * p.nv; uint2* y = p.y + px * p.nv; uint2 in[4]; float sum = 0;
  for (int i = 0, v = lane; v < p.nv; i++, v += 32) { const uint2 u = in[i] = x[v]; const float a = unhalf(u.x, 0), b = unhalf(u.x, 1), c = unhalf(u.y, 0), d = unhalf(u.y, 1); sum += a * a + b * b + c * c + d * d; }
  for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(~0u, sum, d);
  const float k = 1.0f / fmaxf(sqrtf(sum), 1e-12f);
  for (int i = 0, v = lane; v < p.nv; i++, v += 32) {
    const uint2 u = in[i]; const float4 s = p.s[v]; float f[4] = {unhalf(u.x, 0) * k * s.x, unhalf(u.x, 1) * k * s.y, unhalf(u.y, 0) * k * s.z, unhalf(u.y, 1) * k * s.w};
    if (SILU) for (int j = 0; j < 4; j++) f[j] = f[j] / (1.0f + __expf(-f[j]));
    const __half2 h[2] = {__floats2half2_rn(f[0], f[1]), __floats2half2_rn(f[2], f[3])}; y[v] = *reinterpret_cast<const uint2*>(h);
  }
}

namespace {
using T = at::Tensor;
// x: [T+KT-1,H,W,C] fp16. w: packed weights [N/96,KT,C/16,9,6,32,8] fp16. add: optional, same shape and type as y. y: [T,H,W,N] fp16 or bf16
void conv(const T& x, const T& w, const T& bias, const c10::optional<T>& add, const T& y) {
  const int64_t KT = w.size(1), C = x.size(3), N = y.size(3); const bool fo = y.scalar_type() == at::kHalf;
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && y.is_contiguous() && w.is_contiguous() && x.scalar_type() == at::kHalf && w.scalar_type() == at::kHalf && (fo || y.scalar_type() == at::kBFloat16), "fdn_conv: types");
  TORCH_CHECK((KT == 1 || KT == 3 || (KT == 4 && fo && y.size(0) % 2 == 0)) && C % 16 == 0 && N % NB == 0 && w.numel() == N * C * KT * 9 && x.size(0) == y.size(0) + (KT == 1 ? 0 : 2) && x.size(1) == y.size(1) && x.size(2) == y.size(2), "fdn_conv: shapes");
  TORCH_CHECK(bias.scalar_type() == at::kFloat && bias.numel() == N && bias.is_contiguous() && bias.is_cuda(), "fdn_conv: bias must be N floats");
  if (add) TORCH_CHECK(add->sizes() == y.sizes() && add->scalar_type() == y.scalar_type() && add->is_contiguous(), "fdn_conv: add must match y");
  const c10::DeviceGuard g(x.device()); const int H = x.size(1), W = x.size(2);
  const Args a{static_cast<const uint4*>(x.data_ptr()), static_cast<const uint4*>(w.data_ptr()), static_cast<const float*>(bias.data_ptr()), add ? static_cast<const uint16_t*>(add->data_ptr()) : nullptr,
               static_cast<uint16_t*>(y.data_ptr()), H, W, static_cast<int>(C / 16), static_cast<int>(N), static_cast<int64_t>(H) * W};
  const dim3 n((W + TILE - 1) / TILE, (H + TILE - 1) / TILE * y.size(0), N / NB); const cudaStream_t s = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  if (KT == 4) wino_kernel<<<dim3((W + WT - 1) / WT, (H + WT - 1) / WT * (y.size(0) / 2), N / NB), 256, 0, s>>>(a);
  else if (KT == 3) { if (fo) conv_kernel<3, true><<<n, 256, 0, s>>>(a); else conv_kernel<3, false><<<n, 256, 0, s>>>(a); }
  else { if (fo) conv_kernel<1, true><<<n, 256, 0, s>>>(a); else conv_kernel<1, false><<<n, 256, 0, s>>>(a); }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fdn_conv: launch failed");
}
void norm_act(const T& x, const T& y, const T& s, bool silu) {
  const int64_t C = x.size(3); TORCH_CHECK(x.is_cuda() && x.dim() == 4 && x.sizes() == y.sizes() && x.is_contiguous() && y.is_contiguous() && x.scalar_type() == at::kHalf && y.scalar_type() == at::kHalf && C % 4 == 0 && C <= 512, "fdn_conv: norm_act shape");
  TORCH_CHECK(s.is_cuda() && s.numel() == C && s.is_contiguous() && s.scalar_type() == at::kFloat, "fdn_conv: s must be C floats");
  const c10::DeviceGuard g(x.device()); const cudaStream_t q = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  const NormArgs a{static_cast<const uint2*>(x.data_ptr()), static_cast<uint2*>(y.data_ptr()), static_cast<const float4*>(s.data_ptr()), x.numel() / C, static_cast<int>(C / 4)}; const dim3 n(static_cast<unsigned>((a.n + 7) / 8));
  if (silu) norm_kernel<true><<<n, 256, 0, q>>>(a); else norm_kernel<false><<<n, 256, 0, q>>>(a);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fdn_conv: launch failed");
}
}  // namespace
PYBIND11_MODULE(fdn_conv, m) { m.def("norm_act", &norm_act); m.def("conv", &conv, py::arg("x"), py::arg("w"), py::arg("bias"), py::arg("add"), py::arg("y")); }
