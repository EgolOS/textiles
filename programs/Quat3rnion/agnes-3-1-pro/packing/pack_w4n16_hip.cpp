#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>

// Fast gfx1151 HIP packer for NemoChonk W4-N16K16 (Sylvester H_128 + 5-pt MSE INT4 [-7,7]).
// Input:  w_bf16 [E * M, K] uint16 (raw BF16 bits)
// Output: wq     [E, M/16, K/G, G/16, 16_lane, 2_i32] int32
//         wsc    [E, M/16, K/G, 16_lane] uint16 (IEEE float16 bits)
// Supports G=256 (K%256==0) and G=128 (K%128==0).
// Grid: (K/G, E * M, 1), blockDim: (G/4, 1, 1) -> 64 threads (2 waves) for G=256, 32 threads (1 wave) for G=128.

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    uint32_t bits = ((uint32_t)u) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float f) {
    __half h = __float2half_rn(f);
    return *reinterpret_cast<uint16_t*>(&h);
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t u) {
    __half h = *reinterpret_cast<__half*>(&u);
    return __half2float(h);
}

// Wave32 Sylvester H_128 / sqrt(128) in registers (each lane holds 4 elements).
__device__ __forceinline__ void h128_wave32(float v[4], int lane) {
    float s0 = v[0] + v[1], s1 = v[0] - v[1];
    float s2 = v[2] + v[3], s3 = v[2] - v[3];
    v[0] = s0 + s2; v[1] = s1 + s3;
    v[2] = s0 - s2; v[3] = s1 - s3;
    #pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        bool neg = (lane & m) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float p = __shfl_xor(v[i], m, 32);
            v[i] = neg ? (p - v[i]) : (v[i] + p);
        }
    }
    const float inv_sq = 0.08838834764831843f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= inv_sq;
}

template<int G>
__global__ void pack_w4n16_kernel(
    const uint16_t* __restrict__ w_bf16,
    int32_t* __restrict__ wq,
    uint16_t* __restrict__ wsc,
    int M, int K
) {
    const int nkg = K / G;
    const int ksteps = G / 16;
    const int n16 = M / 16;
    const int kg = blockIdx.x;
    const int global_row = blockIdx.y; // e * M + m
    const int e = global_row / M;
    const int m = global_row - e * M;
    const int tile = m >> 4;
    const int row16 = m & 15;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    // Load 4 BF16 weights -> f32 and apply Sylvester H_128
    const size_t base_k = (size_t)global_row * K + (size_t)kg * G + wave * 128 + lane * 4;
    float r[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) r[i] = bf16_to_f32(w_bf16[base_k + i]);
    h128_wave32(r, lane);

    // Group amax across wave(s)
    float lmax = fmaxf(fmaxf(fabsf(r[0]), fabsf(r[1])), fmaxf(fabsf(r[2]), fabsf(r[3])));
    #pragma unroll
    for (int msh = 16; msh > 0; msh >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, msh, 32));

    __shared__ float s_buf[2];
    float amax = lmax;
    if constexpr (G == 256) {
        if (lane == 0) s_buf[wave] = lmax;
        __syncthreads();
        amax = fmaxf(s_buf[0], s_buf[1]);
        __syncthreads();
    }

    // 5-point MSE-optimal clipping (exact NemoChonk alphas)
    const float alphas[5] = {1.0f, 0.92f, 0.85f, 0.78f, 0.72f};
    float best_err = 1e38f;
    uint16_t best_sc_bits = 0;
    float best_inv = 0.0f;

    #pragma unroll
    for (int ai = 0; ai < 5; ++ai) {
        uint16_t sc_b = f32_to_f16_bits(amax * alphas[ai] / 7.0f);
        float sc_f = f16_bits_to_f32(sc_b);
        float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        float err = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float q = fminf(7.0f, fmaxf(-7.0f, rintf(r[i] * inv)));
            float d = r[i] - q * sc_f;
            err += d * d;
        }
        #pragma unroll
        for (int msh = 16; msh > 0; msh >>= 1) err += __shfl_xor(err, msh, 32);
        if constexpr (G == 256) {
            if (lane == 0) s_buf[wave] = err;
            __syncthreads();
            err = s_buf[0] + s_buf[1];
            __syncthreads();
        }
        if (err < best_err) {
            best_err = err;
            best_sc_bits = sc_b;
            best_inv = inv;
        }
    }

    // Quantize with winning scale and pack 8 nibbles into 1 i32 across even/odd lane pairs
    int q[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float qf = fminf(7.0f, fmaxf(-7.0f, rintf(r[i] * best_inv)));
        q[i] = ((int)qf) & 0xF;
    }
    int p16 = q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12);
    int p16_hi = __shfl_xor(p16, 1, 32);
    int word = (p16 & 0xFFFF) | (p16_hi << 16);

    if ((lane & 1) == 0) {
        int j = lane >> 1;
        int ks = (wave * 8) + (j >> 1);
        int widx = j & 1;
        // wq layout: [E, n16, nkg, ksteps, 16_lane, 2_i32]
        size_t idx = ((((((size_t)e * n16 + tile) * nkg + kg) * ksteps + ks) * 16 + row16) * 2 + widx);
        wq[idx] = word;
    }
    if (tid == 0) {
        size_t sidx = (((size_t)e * n16 + tile) * nkg + kg) * 16 + row16;
        wsc[sidx] = best_sc_bits;
    }
}

extern "C" int hip_pack_w4n16(
    const uint16_t* h_bf16,
    int32_t* h_wq,
    uint16_t* h_wsc,
    int E, int M, int K, int G
) {
    size_t in_bytes = (size_t)E * M * K * 2;
    size_t wq_bytes = (size_t)E * M * K / 2;
    size_t wsc_bytes = (size_t)E * M * (K / G) * 2;
    uint16_t *d_in = nullptr, *d_wsc = nullptr;
    int32_t *d_wq = nullptr;
    if (hipMalloc(&d_in, in_bytes) != hipSuccess) return 1;
    if (hipMalloc(&d_wq, wq_bytes) != hipSuccess) { hipFree(d_in); return 2; }
    if (hipMalloc(&d_wsc, wsc_bytes) != hipSuccess) { hipFree(d_in); hipFree(d_wq); return 3; }
    hipMemcpy(d_in, h_bf16, in_bytes, hipMemcpyHostToDevice);
    dim3 grid(K / G, E * M, 1);
    dim3 block(G / 4, 1, 1);
    if (G == 256) {
        hipLaunchKernelGGL(pack_w4n16_kernel<256>, grid, block, 0, 0, d_in, d_wq, d_wsc, M, K);
    } else if (G == 128) {
        hipLaunchKernelGGL(pack_w4n16_kernel<128>, grid, block, 0, 0, d_in, d_wq, d_wsc, M, K);
    } else {
        hipFree(d_in); hipFree(d_wq); hipFree(d_wsc);
        return 4;
    }
    hipError_t err = hipDeviceSynchronize();
    if (err != hipSuccess) { hipFree(d_in); hipFree(d_wq); hipFree(d_wsc); return 5; }
    hipMemcpy(h_wq, d_wq, wq_bytes, hipMemcpyDeviceToHost);
    hipMemcpy(h_wsc, d_wsc, wsc_bytes, hipMemcpyDeviceToHost);
    hipFree(d_in); hipFree(d_wq); hipFree(d_wsc);
    return 0;
}
