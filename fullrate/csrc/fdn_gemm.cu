// fdn_gemm: block-scaled INT8 matrix multiply for GA102 (sm_86).
//
//   D[i,j] = sum over kb (increasing) of
//              float(int32 sum_{k in kb} A[i,k]*B[j,k]) * (AS[i/128,kb]*BS[j/128,kb])
//
//   A  int8  [m,k] row-major        AS float [ceil(m/128), k/128]
//   B  int8  [n,k] row-major        BS float [ceil(n/128), k/128]
//   D  bf16  [m,n] row-major        k % 128 == 0, n % 8 == 0
//
// One block computes a TM x TN tile of D with 256 threads: 8 warps laid out as
// 4 (rows) x 2 (columns). There is no persistent int32 accumulator: int32 sums live only
// while one group of B columns is processed, and only the float accumulator persists.
//
// FDN_EMU          : compile the kernel body for the CPU against check/emu_prims.h
// FDN_KERNEL_ONLY  : leave out the torch binding (used for a PTX-only syntax check)

#include <cstdint>

#if defined(FDN_EMU)
#include "emu_prims.h"
#else
#include <cuda_runtime.h>

#define FDN_DEV __device__ __forceinline__

extern __shared__ __align__(128) char fdn_smem[];

// ---- PTX primitives. Shared-memory positions are byte offsets from fdn_smem. ----

FDN_DEV uint32_t sm_addr(uint32_t off) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(fdn_smem)) + off;
}

// Empty asm that makes a value look freshly computed. Used inside the k loop so that values
// derived from it are recomputed there instead of being hoisted out and held in registers
// for the whole kernel (304 -> 257 live registers for 192x192 in clang's PTX).
FDN_DEV void hide(int& x) { asm volatile("" : "+r"(x)); }
FDN_DEV void hide(uint32_t& x) { asm volatile("" : "+r"(x)); }
FDN_DEV void hide(const int8_t*& x) {
  unsigned long long v = reinterpret_cast<unsigned long long>(x);
  asm volatile("" : "+l"(v));
  x = reinterpret_cast<const int8_t*>(v);
}

// Thread and block ids through volatile asm, so a second read is a real second read and the
// first result does not have to stay in a register across the k loop.
FDN_DEV int read_tid() { int x; asm volatile("mov.u32 %0, %%tid.x;\n" : "=r"(x)); return x; }
FDN_DEV int read_block() { int x; asm volatile("mov.u32 %0, %%ctaid.x;\n" : "=r"(x)); return x; }

// Asynchronous 16-byte global -> shared copy, cached in L2 only.
FDN_DEV void cp16(uint32_t off, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sm_addr(off)), "l"(src));
}
// Asynchronous 4-byte copy (.cg only exists for 16 bytes).
FDN_DEV void cp4(uint32_t off, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(sm_addr(off)), "l"(src));
}
FDN_DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
FDN_DEV void cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }

// Four 8x16-byte matrices; lanes 0-7, 8-15, 16-23, 24-31 give the row addresses of
// matrices 0..3. Lane L receives bytes 4*(L%4)..+3 of row L/4 of each matrix.
FDN_DEV void ld4(uint32_t off, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(sm_addr(off)));
}

// d += A(16x32) * B(32x8), int8 in, int32 out.
FDN_DEV void mma(int32_t* d, const uint32_t* a, const uint32_t* b) {
  int32_t r0, r1, r2, r3;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
        "r"(d[0]), "r"(d[1]), "r"(d[2]), "r"(d[3]));
  d[0] = r0; d[1] = r1; d[2] = r2; d[3] = r3;
}

// acc += float(v) * s with one rounding (a fused multiply-add, which is what nvcc makes of
// `acc += __int2float_rn(v) * s`). Written as volatile asm to pin its place in the PTX:
// as plain C++, LLVM pushed every one of these to the end of the k-block, which kept all
// int32 sums alive at once (457 live registers against 304 for 192x192 in clang's PTX).
FDN_DEV void add_scaled(float& acc, int32_t v, float s) {
  asm volatile(
      "{ .reg .f32 x;\n cvt.rn.f32.s32 x, %1;\n fma.rn.f32 %0, x, %2, %0;\n }\n"
      : "+f"(acc) : "r"(v), "f"(s));
}

// Two floats -> packed bf16x2, round to nearest even. PTX puts the FIRST source in the
// UPPER half, so `lo` (the lower column) is passed second.
FDN_DEV uint32_t pack_bf16(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

// Going through a plain pointer variable makes the compiler use the alignment of the target
// type; casting `fdn_smem + off` directly made clang emit byte-wise accesses.
FDN_DEV void sm_st32(uint32_t off, uint32_t v) {
  char* const q = fdn_smem + off;
  *reinterpret_cast<uint32_t*>(q) = v;
}
FDN_DEV uint4 sm_ld16(uint32_t off) {
  const char* const q = fdn_smem + off;
  return *reinterpret_cast<const uint4*>(q);
}
FDN_DEV float4 sm_ld4f(uint32_t off) {
  const char* const q = fdn_smem + off;
  return *reinterpret_cast<const float4*>(q);
}
FDN_DEV void gl_st16(void* dst, uint4 v) { *reinterpret_cast<uint4*>(dst) = v; }
#endif  // FDN_EMU

struct GemmArgs {
  const int8_t* A;
  const float* AS;
  const int8_t* B;
  const float* BS;
  uint16_t* D;
  int m, n, k;
  int G;  // row-tiles per strip, 1 <= G <= ceil(m/TM)
};

template <int TM, int TN>
struct FdnLayout {
  static_assert(TM % 64 == 0 && TN % 64 == 0, "tiles are multiples of 64");
  static_assert(TM <= 256 && TN <= 256, "a tile may touch at most two scale blocks");
  static constexpr uint32_t SA = TM * 128;       // one stage of A
  static constexpr uint32_t SB = TN * 128;       // one stage of B
  static constexpr uint32_t A0 = 0;              // A stages 0,1
  static constexpr uint32_t B0 = 2 * SA;         // B stages 0,1
  static constexpr uint32_t S0 = 2 * (SA + SB);  // scale stages 0,1: {as0, as1, bs0, bs1}
  static constexpr uint32_t BYTES = S0 + 2 * 16;
  static_assert(TM * TN * 2 <= S0, "the bf16 output tile must fit over the A/B buffers");
};

// Byte offset of 16-byte chunk `chunk` (0..7) of row `row` in a 128-byte-wide buffer. The
// XOR sends the 8 rows of one ldmatrix 8x16-byte matrix to 8 different groups of 4 banks.
FDN_DEV uint32_t swz128(int row, int chunk) {
  return (static_cast<uint32_t>(row) << 7) | (static_cast<uint32_t>(chunk ^ (row & 7)) << 4);
}

// Top-left corner of this block's tile. Order: strips of G row-tiles; inside a strip all
// column-tiles, rows fastest. The last strip may have fewer than G row-tiles.
template <int TM, int TN>
FDN_DEV void tile_origin(const GemmArgs& p, int& row0, int& col0) {
  const int id = read_block();
  const int mt = (p.m + TM - 1) / TM;
  const int nt = (p.n + TN - 1) / TN;
  const int per_strip = p.G * nt;
  const int strip = id / per_strip;
  const int local = id - strip * per_strip;
  const int left = mt - strip * p.G;
  const int h = left < p.G ? left : p.G;
  row0 = (strip * p.G + local % h) * TM;
  col0 = (local / h) * TN;
}

// Float accumulators -> bf16 tile in shared memory -> D.
template <int TM, int TN>
FDN_DEV void store_tile(const GemmArgs& p, const float (&acc)[TN / 16][TM / 64][4]) {
  const int t = read_tid();
  const int lane = t & 31;
  const int warp_row = ((t >> 5) & 3) * (TM / 4);
  const int warp_chunk = (t >> 7) * (TN / 16);  // 8 columns = 16 bytes = 1 chunk

  // Registers -> shared, TM x TN bf16, chunk order XOR-swizzled inside each 128-byte line.
#pragma unroll
  for (int c = 0; c < TN / 16; ++c)
#pragma unroll
    for (int r = 0; r < TM / 64; ++r)
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row = warp_row + 16 * r + (lane >> 2) + 8 * half;
        const int chunk = warp_chunk + c;
        const uint32_t off = static_cast<uint32_t>(row * (TN * 2)) +
                             (static_cast<uint32_t>(chunk ^ (row & 7)) << 4) + (lane & 3) * 4;
        sm_st32(off, pack_bf16(acc[c][r][2 * half], acc[c][r][2 * half + 1]));
      }
  __syncthreads();

  // Shared -> global: each warp writes whole 128-byte lines in 16-byte vectors.
  int row0, col0;
  tile_origin<TM, TN>(p, row0, col0);
  const int trow = t >> 3, tch = t & 7;
  const int mlim = p.m - row0;  // valid rows in this tile (may exceed TM)
  const int nlim = p.n - col0;  // valid columns in this tile (may exceed TN)
  uint16_t* const dst = p.D + static_cast<int64_t>(row0 + trow) * p.n + col0 + tch * 8;
#pragma unroll
  for (int i = 0; i < TM / 32; ++i)
#pragma unroll
    for (int l = 0; l < TN / 64; ++l) {
      const int row = trow + 32 * i;
      // n % 8 == 0 and tiles start on multiples of 64, so a chunk is all in or all out.
      if (row < mlim && l * 64 + tch * 8 < nlim) {
        const uint32_t off = static_cast<uint32_t>(row * (TN * 2)) +
                             (static_cast<uint32_t>((l * 8 + tch) ^ (row & 7)) << 4);
        gl_st16(dst + static_cast<int64_t>(i) * 32 * p.n + l * 64, sm_ld16(off));
      }
    }
}

// CB = B atoms (8 columns each) handled together. It only sets how many independent MMA
// chains a warp has in flight (RA*CB) against how many registers that costs.
template <int TM, int TN, int CB>
__global__ __launch_bounds__(256, 1) void fdn_gemm_kernel(const GemmArgs p) {
  using L = FdnLayout<TM, TN>;
  constexpr int RA = TM / 4 / 16;  // 16-row atoms per warp
  constexpr int CA = TN / 2 / 8;   // 8-column atoms per warp
  static_assert(CA % CB == 0, "CB must divide the column atoms of a warp");

  const int K = p.k >> 7;
  const int t = read_tid();
  const int lane = t & 31;
  const int warp_row = ((t >> 5) & 3) * (TM / 4);  // first tile row of this warp
  const int warp_col = (t >> 7) * (TN / 2);        // first tile column of this warp

  int row0, col0;
  tile_origin<TM, TN>(p, row0, col0);

  // ---- scales: a tile touches scale block ab0 and, from in-tile row aedge on, ab0+1 ----
  const int ab0 = row0 >> 7, bb0 = col0 >> 7;
  const int aedge = 128 - (row0 & 127);
  const int bedge = 128 - (col0 & 127);
  const float* scale_src;  // threads 0..3 each copy one of {as0, as1, bs0, bs1}
  {
    const int alast = (p.m - 1) >> 7, blast = (p.n - 1) >> 7;
    int blk = (t & 2) ? bb0 : ab0;
    const int last = (t & 2) ? blast : alast;
    if ((t & 1) && blk < last) ++blk;  // clamped at the end, where the value is unused
    scale_src = ((t & 2) ? p.BS : p.AS) + static_cast<int64_t>(blk) * K;
  }

  // ---- global -> shared: thread t copies chunk t%8 of rows t/8 + 32*i ----
  const int trow = t >> 3, tch = t & 7;
  const uint32_t cp_off = swz128(trow, tch);  // (row & 7) does not change with +32*i
  const int8_t* srcA = p.A + static_cast<int64_t>(row0 + trow) * p.k + tch * 16;
  const int8_t* srcB = p.B + static_cast<int64_t>(col0 + trow) * p.k + tch * 16;
  const int aleft = p.m - row0 - trow;  // tile row trow + 32*i exists iff 32*i < aleft
  const int bleft = p.n - col0 - trow;

  // Called with kb = 0, 1, 2, ...; the source pointers advance by one k-block per call.
  auto load = [&](int kb, uint32_t stage) {
    if (kb < K) {
      const int64_t step = static_cast<int64_t>(p.k) * 32;
      const int8_t* ga = srcA;
      const int8_t* gb = srcB;
      int al = aleft, bl = bleft;
      uint32_t off = cp_off;
      hide(al); hide(bl); hide(off);
#pragma unroll
      for (int i = 0; i < TM / 32; ++i) {
        if (32 * i < al) cp16(L::A0 + stage * L::SA + off + i * 4096, ga);
        ga += step;
        hide(ga);
      }
#pragma unroll
      for (int i = 0; i < TN / 32; ++i) {
        if (32 * i < bl) cp16(L::B0 + stage * L::SB + off + i * 4096, gb);
        gb += step;
        hide(gb);
      }
      if (t < 4) cp4(L::S0 + stage * 16 + t * 4, scale_src + kb);
    }
    srcA += 128;
    srcB += 128;
    cp_commit();  // an empty group past the last k-block keeps wait_group counts right
  };

  // ---- shared -> register offsets ----
  // A atom, k-step ks: matrices {rows 0-7, rows 8-15} x {bytes 0-15, bytes 16-31} of the
  // 32-byte window; ks moves the chunk by 2, i.e. flips offset bits 5-6 under the XOR.
  const uint32_t aoff = swz128(warp_row + (lane & 15), lane >> 4);
  // B atom, half h: 8 rows (= columns of D) x 64 bytes = k-steps 2h and 2h+1.
  const uint32_t boff = swz128(warp_col + (lane & 7), lane >> 3);
  // First row / column atom offset inside this warp that belongs to the next scale block.
  const int asplit = aedge - warp_row;
  const int bsplit = bedge - warp_col;

  float acc[CA][RA][4];
#pragma unroll
  for (int c = 0; c < CA; ++c)
#pragma unroll
    for (int r = 0; r < RA; ++r)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[c][r][i] = 0.f;

  load(0, 0);
  load(1, 1);

#pragma unroll 1
  for (int kb = 0; kb < K; ++kb) {
    const uint32_t stage = kb & 1;
    cp_wait1();  // groups 0..kb+1 are committed, so group kb has landed
    __syncthreads();

    const float4 sc = sm_ld4f(L::S0 + stage * 16);
    uint32_t ao = aoff, bo = boff;
    int as_at = asplit, bs_at = bsplit;
    hide(ao); hide(bo); hide(as_at); hide(bs_at);
    const uint32_t sa = L::A0 + stage * L::SA;
    const uint32_t sb = L::B0 + stage * L::SB;

    uint32_t a[RA][16];  // [row atom][4 k-steps x 4 registers]
#pragma unroll
    for (int r = 0; r < RA; ++r)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) ld4(sa + (ao ^ (ks << 5)) + r * 2048, &a[r][4 * ks]);

#pragma unroll
    for (int c0 = 0; c0 < CA; c0 += CB) {
      uint32_t b[CB][8];  // [column atom][4 k-steps x 2 registers]
#pragma unroll
      for (int c = 0; c < CB; ++c)
#pragma unroll
        for (int h = 0; h < 2; ++h) ld4(sb + (bo ^ (h << 6)) + (c0 + c) * 1024, &b[c][4 * h]);

      int32_t isum[CB][RA][4];
#pragma unroll
      for (int c = 0; c < CB; ++c)
#pragma unroll
        for (int r = 0; r < RA; ++r)
#pragma unroll
          for (int i = 0; i < 4; ++i) isum[c][r][i] = 0;

      // k-step outermost: consecutive MMAs belong to different accumulator chains.
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
#pragma unroll
        for (int c = 0; c < CB; ++c)
#pragma unroll
          for (int r = 0; r < RA; ++r) mma(isum[c][r], &a[r][4 * ks], &b[c][2 * ks]);

#pragma unroll
      for (int c = 0; c < CB; ++c) {
        const float bs = (8 * (c0 + c) >= bs_at) ? sc.w : sc.z;
#pragma unroll
        for (int r = 0; r < RA; ++r) {
          const float as = (16 * r >= as_at) ? sc.y : sc.x;
          const float s = as * bs;  // rounded product first, as in the reference
#pragma unroll
          for (int i = 0; i < 4; ++i)
            add_scaled(acc[c0 + c][r][i], isum[c][r][i], s);
        }
      }
    }

    __syncthreads();  // every warp is done reading this stage
    load(kb + 2, stage);
  }
  // All real copy groups have completed (the last two are empty) and the barrier above
  // follows the last read, so shared memory can be reused for the output tile.

  // Ids and tile position are recomputed here on purpose (see read_tid).
  store_tile<TM, TN>(p, acc);
}

#if !defined(FDN_EMU) && !defined(FDN_KERNEL_ONLY)
// ------------------------------- torch binding -------------------------------
#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace {

void check_cuda(cudaError_t e, const char* what) {
  TORCH_CHECK(e == cudaSuccess, "fdn_gemm: ", what, ": ", cudaGetErrorString(e));
}

template <int TM, int TN, int CB>
void launch(GemmArgs p, cudaStream_t stream) {
  const int64_t mt = (static_cast<int64_t>(p.m) + TM - 1) / TM;
  const int64_t nt = (static_cast<int64_t>(p.n) + TN - 1) / TN;
  TORCH_CHECK(mt * nt <= INT32_MAX, "fdn_gemm: too many tiles");
  if (p.G > mt) p.G = static_cast<int>(mt);
  auto fn = fdn_gemm_kernel<TM, TN, CB>;
  constexpr int bytes = FdnLayout<TM, TN>::BYTES;
  check_cuda(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes),
             "setting shared memory size");
  fn<<<dim3(static_cast<unsigned>(mt * nt)), dim3(256), bytes, stream>>>(p);
  check_cuda(cudaGetLastError(), "launch");
}

bool aligned16(const void* q) { return reinterpret_cast<uintptr_t>(q) % 16 == 0; }

void fdn_gemm(const at::Tensor& A, const at::Tensor& AS, const at::Tensor& B,
              const at::Tensor& BS, const at::Tensor& D, int tm, int tn, int G) {
  for (const at::Tensor* x : {&A, &AS, &B, &BS, &D}) {
    TORCH_CHECK(x->is_cuda() && x->device() == A.device(),
                "fdn_gemm: all tensors must be on the same CUDA device");
    TORCH_CHECK(x->dim() == 2 && x->is_contiguous(),
                "fdn_gemm: all tensors must be 2-D and contiguous");
  }
  TORCH_CHECK(A.scalar_type() == at::kChar && B.scalar_type() == at::kChar,
              "fdn_gemm: A and B must be int8");
  TORCH_CHECK(AS.scalar_type() == at::kFloat && BS.scalar_type() == at::kFloat,
              "fdn_gemm: AS and BS must be float32");
  TORCH_CHECK(D.scalar_type() == at::kBFloat16, "fdn_gemm: D must be bfloat16");

  const int64_t m = A.size(0), n = B.size(0), k = A.size(1);
  TORCH_CHECK(B.size(1) == k && k > 0 && k % 128 == 0,
              "fdn_gemm: A and B need the same k, a positive multiple of 128");
  TORCH_CHECK(n % 8 == 0, "fdn_gemm: n must be a multiple of 8");
  // The margin keeps row0 + TM and (m + TM - 1) inside int32.
  TORCH_CHECK(m < INT32_MAX - 512 && n < INT32_MAX - 512 && k < INT32_MAX - 512,
              "fdn_gemm: dimension too large");
  TORCH_CHECK(AS.size(0) == (m + 127) / 128 && AS.size(1) == k / 128, "fdn_gemm: AS shape");
  TORCH_CHECK(BS.size(0) == (n + 127) / 128 && BS.size(1) == k / 128, "fdn_gemm: BS shape");
  TORCH_CHECK(D.size(0) == m && D.size(1) == n, "fdn_gemm: D must be [m, n]");
  TORCH_CHECK(G >= 1, "fdn_gemm: G must be at least 1");
  if (m == 0 || n == 0) return;
  TORCH_CHECK(aligned16(A.data_ptr()) && aligned16(B.data_ptr()) && aligned16(D.data_ptr()),
              "fdn_gemm: A, B and D must be 16-byte aligned");

  GemmArgs p;
  p.A = static_cast<const int8_t*>(A.data_ptr());
  p.AS = static_cast<const float*>(AS.data_ptr());
  p.B = static_cast<const int8_t*>(B.data_ptr());
  p.BS = static_cast<const float*>(BS.data_ptr());
  p.D = static_cast<uint16_t*>(D.data_ptr());
  p.m = static_cast<int>(m);
  p.n = static_cast<int>(n);
  p.k = static_cast<int>(k);
  p.G = G;

  const c10::DeviceGuard guard(A.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(A.device().index()).stream();
  switch (tm * 1000 + tn) {
    case 128128: launch<128, 128, 2>(p, stream); break;
    case 192128: launch<192, 128, 2>(p, stream); break;
    case 128192: launch<128, 192, 2>(p, stream); break;
    case 192192: launch<192, 192, 1>(p, stream); break;
    case 256128: launch<256, 128, 1>(p, stream); break;
    default:
      TORCH_CHECK(false, "fdn_gemm: unsupported tile ", tm, "x", tn,
                  " (use 128x128, 192x128, 128x192, 192x192 or 256x128)");
  }
}

}  // namespace

PYBIND11_MODULE(fdn_gemm, mod) {
  mod.def("fdn_gemm", &fdn_gemm, "Block-scaled INT8 matmul into a bf16 [m, n] tensor",
          pybind11::arg("A"), pybind11::arg("AS"), pybind11::arg("B"), pybind11::arg("BS"),
          pybind11::arg("D"), pybind11::arg("tm") = 192, pybind11::arg("tn") = 192,
          pybind11::arg("G") = 9);
}
#endif
