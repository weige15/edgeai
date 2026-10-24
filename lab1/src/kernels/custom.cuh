#pragma once
// =============================================================================
//  custom.cuh  --  Your own optimized kernels (Part 4)
// =============================================================================
//  Row-major, FP32:  C (MxN) = alpha * A (MxK) @ B (KxN) + beta * C
//  YOU EDIT THIS FILE.
// =============================================================================
#include "../common.cuh"

// e.g. a vectorized / double-buffered / swizzled variant of the reg2d kernel,
// a shape-dispatching launcher, ... Register each one in src/kernels.cuh.

// -----------------------------------------------------------------------------
// Step 1: custom_vec4 = reg2d (128x128x16, 8x8) + float4 global memory access.
// Each thread moves 4 floats per load/store instruction instead of 1:
// A and B tile loads use LDG.128, and the C write-back uses float4.
// Requires K % 4 == 0, N % 4 == 0 (implied by K % BK, N % BN) and 16-byte
// aligned base pointers (checked by the launcher).
// -----------------------------------------------------------------------------
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    sgemm_vec4(int M, int N, int K, float alpha, const float* __restrict__ A,
               const float* __restrict__ B, float beta,
               float* __restrict__ C) {
  static_assert(BK % 4 == 0 && BN % 4 == 0 && TN % 4 == 0, "float4 tiles");
  constexpr int NT = (BM / TM) * (BN / TN);
  __shared__ float As[BK][BM];  // transposed: As[k][m] = A[m][k]
  __shared__ __align__(16) float Bs[BK][BN];
  const int tid = threadIdx.x;
  const int tr = tid / (BN / TN), tc = tid % (BN / TN);
  float acc[TM][TN] = {};
  float ra[TM], rb[TN];
  const int blockRow = blockIdx.y * BM, blockCol = blockIdx.x * BN;
  for (int k0 = 0; k0 < K; k0 += BK) {
    // A tile: BM x BK floats = BM * BK/4 float4s, numbered row-major.
    for (int e = tid; e < BM * BK / 4; e += NT) {
      const int m = e / (BK / 4), k = (e % (BK / 4)) * 4;
      const float4 v = *reinterpret_cast<const float4*>(
          &A[(size_t)(blockRow + m) * K + (k0 + k)]);
      As[k + 0][m] = v.x;  // transposed store stays scalar
      As[k + 1][m] = v.y;
      As[k + 2][m] = v.z;
      As[k + 3][m] = v.w;
    }
    // B tile: BK x BN floats = BK * BN/4 float4s; same layout in smem.
    for (int e = tid; e < BK * BN / 4; e += NT) {
      const int k = e / (BN / 4), n = (e % (BN / 4)) * 4;
      *reinterpret_cast<float4*>(&Bs[k][n]) = *reinterpret_cast<const float4*>(
          &B[(size_t)(k0 + k) * N + (blockCol + n)]);
    }
    __syncthreads();
    for (int k = 0; k < BK; ++k) {
      for (int i = 0; i < TM; ++i) ra[i] = As[k][tr * TM + i];
      for (int j = 0; j < TN; ++j) rb[j] = Bs[k][tc * TN + j];
      for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i][j] += ra[i] * rb[j];
    }
    __syncthreads();
  }
  // Write-back: TN/4 float4s per row of the thread's sub-tile.
  for (int i = 0; i < TM; ++i) {
    for (int j = 0; j < TN; j += 4) {
      float4* p = reinterpret_cast<float4*>(
          &C[(size_t)(blockRow + tr * TM + i) * N + (blockCol + tc * TN + j)]);
      float4 c = *p;
      c.x = alpha * acc[i][j + 0] + beta * c.x;
      c.y = alpha * acc[i][j + 1] + beta * c.y;
      c.z = alpha * acc[i][j + 2] + beta * c.z;
      c.w = alpha * acc[i][j + 3] + beta * c.w;
      *p = c;
    }
  }
}

inline bool aligned16(const void* p) {
  return (reinterpret_cast<size_t>(p) & 15) == 0;
}

template <int BM, int BN, int BK, int TM, int TN>
bool launch_vec4(int M, int N, int K, float alpha, const float* A,
                 const float* B, float beta, float* C, cudaStream_t s) {
  constexpr int kThreads = (BM / TM) * (BN / TN);
  if (M % BM || N % BN || K % BK) return false;
  if (!aligned16(A) || !aligned16(B) || !aligned16(C)) return false;
  dim3 grid(N / BN, M / BM);
  sgemm_vec4<BM, BN, BK, TM, TN>
      <<<grid, kThreads, 0, s>>>(M, N, K, alpha, A, B, beta, C);
  return true;
}

// -----------------------------------------------------------------------------
// Step 2: custom_vec4_nobank = custom_vec4 + conflict-free Bs reads.
// In custom_vec4, thread tc reads Bs[k][tc*TN .. +TN-1]: neighbours start TN=8
// floats apart, so tc and tc+4 hit the same banks (268M load conflicts).
// Here a thread's TN columns are split into TN/4 float4 pieces spaced
// kPieceStride = (BN/TN)*4 apart: piece p covers columns
// p*kPieceStride + tc*4 .. +3. Neighbours now start 4 floats apart, so
// 8 consecutive tc cover all 32 banks. The C write-back uses the same mapping.
// -----------------------------------------------------------------------------
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    sgemm_vec4_nobank(int M, int N, int K, float alpha,
                      const float* __restrict__ A, const float* __restrict__ B,
                      float beta, float* __restrict__ C) {
  static_assert(BK % 4 == 0 && BN % 4 == 0 && TN % 4 == 0, "float4 tiles");
  constexpr int NT = (BM / TM) * (BN / TN);
  constexpr int kPieceStride = (BN / TN) * 4;  // 64 for BN=128, TN=8
  __shared__ float As[BK][BM];  // transposed: As[k][m] = A[m][k]
  __shared__ __align__(16) float Bs[BK][BN];
  const int tid = threadIdx.x;
  const int tr = tid / (BN / TN), tc = tid % (BN / TN);
  float acc[TM][TN] = {};
  float ra[TM], rb[TN];
  const int blockRow = blockIdx.y * BM, blockCol = blockIdx.x * BN;
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int e = tid; e < BM * BK / 4; e += NT) {
      const int m = e / (BK / 4), k = (e % (BK / 4)) * 4;
      const float4 v = *reinterpret_cast<const float4*>(
          &A[(size_t)(blockRow + m) * K + (k0 + k)]);
      As[k + 0][m] = v.x;
      As[k + 1][m] = v.y;
      As[k + 2][m] = v.z;
      As[k + 3][m] = v.w;
    }
    for (int e = tid; e < BK * BN / 4; e += NT) {
      const int k = e / (BN / 4), n = (e % (BN / 4)) * 4;
      *reinterpret_cast<float4*>(&Bs[k][n]) = *reinterpret_cast<const float4*>(
          &B[(size_t)(k0 + k) * N + (blockCol + n)]);
    }
    __syncthreads();
    for (int k = 0; k < BK; ++k) {
      for (int i = 0; i < TM; ++i) ra[i] = As[k][tr * TM + i];
      for (int p = 0; p < TN / 4; ++p)
        *reinterpret_cast<float4*>(&rb[p * 4]) =
            *reinterpret_cast<const float4*>(&Bs[k][p * kPieceStride + tc * 4]);
      for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i][j] += ra[i] * rb[j];
    }
    __syncthreads();
  }
  for (int i = 0; i < TM; ++i) {
    for (int p = 0; p < TN / 4; ++p) {
      float4* ptr = reinterpret_cast<float4*>(
          &C[(size_t)(blockRow + tr * TM + i) * N +
             (blockCol + p * kPieceStride + tc * 4)]);
      float4 c = *ptr;
      c.x = alpha * acc[i][p * 4 + 0] + beta * c.x;
      c.y = alpha * acc[i][p * 4 + 1] + beta * c.y;
      c.z = alpha * acc[i][p * 4 + 2] + beta * c.z;
      c.w = alpha * acc[i][p * 4 + 3] + beta * c.w;
      *ptr = c;
    }
  }
}

template <int BM, int BN, int BK, int TM, int TN>
bool launch_vec4_nobank(int M, int N, int K, float alpha, const float* A,
                        const float* B, float beta, float* C, cudaStream_t s) {
  constexpr int kThreads = (BM / TM) * (BN / TN);
  if (M % BM || N % BN || K % BK) return false;
  if (!aligned16(A) || !aligned16(B) || !aligned16(C)) return false;
  dim3 grid(N / BN, M / BM);
  sgemm_vec4_nobank<BM, BN, BK, TM, TN>
      <<<grid, kThreads, 0, s>>>(M, N, K, alpha, A, B, beta, C);
  return true;
}

// -----------------------------------------------------------------------------
// Step 3: custom_vec4_nobank_dbuf = custom_vec4_nobank + double buffering.
// Two shared buffers per operand. While computing tile t from buffer t%2,
// each thread already has the global loads for tile t+1 in flight (held in
// registers); after the compute it stores them into buffer (t+1)%2. Writing
// the other buffer means one __syncthreads() per tile is enough.
// Register staging (no cp.async) so it also runs on sm_75 (T4).
// -----------------------------------------------------------------------------
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    sgemm_vec4_nobank_dbuf(int M, int N, int K, float alpha,
                           const float* __restrict__ A,
                           const float* __restrict__ B, float beta,
                           float* __restrict__ C) {
  static_assert(BK % 4 == 0 && BN % 4 == 0 && TN % 4 == 0, "float4 tiles");
  constexpr int NT = (BM / TM) * (BN / TN);
  constexpr int kPieceStride = (BN / TN) * 4;
  constexpr int kLoadsA = BM * BK / 4 / NT;  // float4s per thread per tile
  constexpr int kLoadsB = BK * BN / 4 / NT;
  static_assert(kLoadsA * NT * 4 == BM * BK && kLoadsB * NT * 4 == BK * BN,
                "tiles must split evenly into float4s across threads");
  __shared__ float As[2][BK][BM];  // transposed: As[b][k][m] = A[m][k]
  __shared__ __align__(16) float Bs[2][BK][BN];
  const int tid = threadIdx.x;
  const int tr = tid / (BN / TN), tc = tid % (BN / TN);
  float acc[TM][TN] = {};
  float ra[TM], rb[TN];
  float4 nextA[kLoadsA], nextB[kLoadsB];  // tile t+1, staged in registers
  const int blockRow = blockIdx.y * BM, blockCol = blockIdx.x * BN;

  // Global -> registers for the tile starting at k0 (same mapping as vec4).
  auto loadGlobal = [&](int k0) {
    for (int l = 0; l < kLoadsA; ++l) {
      const int e = tid + l * NT;
      const int m = e / (BK / 4), k = (e % (BK / 4)) * 4;
      nextA[l] = *reinterpret_cast<const float4*>(
          &A[(size_t)(blockRow + m) * K + (k0 + k)]);
    }
    for (int l = 0; l < kLoadsB; ++l) {
      const int e = tid + l * NT;
      const int k = e / (BN / 4), n = (e % (BN / 4)) * 4;
      nextB[l] = *reinterpret_cast<const float4*>(
          &B[(size_t)(k0 + k) * N + (blockCol + n)]);
    }
  };
  // Registers -> shared buffer b.
  auto storeShared = [&](int b) {
    for (int l = 0; l < kLoadsA; ++l) {
      const int e = tid + l * NT;
      const int m = e / (BK / 4), k = (e % (BK / 4)) * 4;
      As[b][k + 0][m] = nextA[l].x;
      As[b][k + 1][m] = nextA[l].y;
      As[b][k + 2][m] = nextA[l].z;
      As[b][k + 3][m] = nextA[l].w;
    }
    for (int l = 0; l < kLoadsB; ++l) {
      const int e = tid + l * NT;
      const int k = e / (BN / 4), n = (e % (BN / 4)) * 4;
      *reinterpret_cast<float4*>(&Bs[b][k][n]) = nextB[l];
    }
  };

  loadGlobal(0);
  storeShared(0);
  __syncthreads();
  int cur = 0;
  for (int k0 = 0; k0 < K; k0 += BK) {
    const bool hasNext = k0 + BK < K;
    if (hasNext) loadGlobal(k0 + BK);  // in flight during the FMAs below
    for (int k = 0; k < BK; ++k) {
      for (int i = 0; i < TM; ++i) ra[i] = As[cur][k][tr * TM + i];
      for (int p = 0; p < TN / 4; ++p)
        *reinterpret_cast<float4*>(&rb[p * 4]) = *reinterpret_cast<const float4*>(
            &Bs[cur][k][p * kPieceStride + tc * 4]);
      for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i][j] += ra[i] * rb[j];
    }
    if (hasNext) storeShared(cur ^ 1);
    __syncthreads();
    cur ^= 1;
  }
  for (int i = 0; i < TM; ++i) {
    for (int p = 0; p < TN / 4; ++p) {
      float4* ptr = reinterpret_cast<float4*>(
          &C[(size_t)(blockRow + tr * TM + i) * N +
             (blockCol + p * kPieceStride + tc * 4)]);
      float4 c = *ptr;
      c.x = alpha * acc[i][p * 4 + 0] + beta * c.x;
      c.y = alpha * acc[i][p * 4 + 1] + beta * c.y;
      c.z = alpha * acc[i][p * 4 + 2] + beta * c.z;
      c.w = alpha * acc[i][p * 4 + 3] + beta * c.w;
      *ptr = c;
    }
  }
}

template <int BM, int BN, int BK, int TM, int TN>
bool launch_vec4_nobank_dbuf(int M, int N, int K, float alpha, const float* A,
                             const float* B, float beta, float* C,
                             cudaStream_t s) {
  constexpr int kThreads = (BM / TM) * (BN / TN);
  if (M % BM || N % BN || K % BK) return false;
  if (!aligned16(A) || !aligned16(B) || !aligned16(C)) return false;
  dim3 grid(N / BN, M / BM);
  sgemm_vec4_nobank_dbuf<BM, BN, BK, TM, TN>
      <<<grid, kThreads, 0, s>>>(M, N, K, alpha, A, B, beta, C);
  return true;
}
