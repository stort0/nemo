#include "basalt/kernels/nemo_cutlass_name.hpp"
#include "nemo_ops.hpp"

#include <climits>
#include <cmath>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

namespace nemo {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void ADD_CUTLASS(f32_gemv_kernel)(const float* __restrict__ w, const float* __restrict__ x,
                                float* __restrict__ y, int n_in, int n_out, int ldx, int ldy) {
    __shared__ float part[8];
    const int row = blockIdx.x;
    const int col = blockIdx.y;
    const int t = threadIdx.x;
    const float* wr = w + (size_t) row * n_in;
    const float* xr = x + (size_t) col * ldx;
    float s = 0.f;
    for (int i = t; i < n_in; i += blockDim.x) s += wr[i] * xr[i];
    s = warp_sum(s);
    if ((t & 31) == 0) part[t >> 5] = s;
    __syncthreads();
    if (t == 0) {
        float v = 0.f;
        for (int i = 0; i < 8; ++i) v += part[i];
        y[(size_t) col * ldy + row] = v;
    }
}

template <int SN>
__global__ void ADD_CUTLASS(f32_gemv_pair_kernel)(const float* __restrict__ wa, const float* __restrict__ wb,
                                     const float* __restrict__ x, float* __restrict__ ya, float* __restrict__ yb,
                                     int n_in_rt, int na, int nb, int ldx, int ldy_a, int ldy_b) {
    __shared__ float part[8];
    const int n_in = SN ? SN : n_in_rt;
    const int t = threadIdx.x;
    const int col = blockIdx.y;
    int row = blockIdx.x;
    const bool is_b = row >= na;
    if (is_b) row -= na;
    const float* w = is_b ? wb : wa;
    float* y = (is_b ? yb : ya) + (size_t) col * (is_b ? ldy_b : ldy_a);
    const float* wr = w + (size_t) row * n_in;
    const float* xr = x + (size_t) col * ldx;
    float s = 0.f;
    if constexpr (SN) {
        constexpr int ITERS = SN / 256;
#pragma unroll
        for (int c = 0; c < ITERS; ++c) {
            const int i = t + c * 256;
            s += wr[i] * xr[i];
        }
    } else {
        for (int i = t; i < n_in; i += blockDim.x) s += wr[i] * xr[i];
    }
    s = warp_sum(s);
    if ((t & 31) == 0) part[t >> 5] = s;
    __syncthreads();
    if (t == 0) {
        float v = 0.f;
        for (int i = 0; i < 8; ++i) v += part[i];
        y[row] = v;
    }
}

template <int NREADS, int SE>
__global__ void ADD_CUTLASS(stream_step_kernel)(float* __restrict__ streams, const float* __restrict__ update,
                                   const float* __restrict__ update2, const float* __restrict__ write,
                                   const float* __restrict__ mix, const float* __restrict__ read_w0,
                                   const float* __restrict__ norm0, float* __restrict__ out0,
                                   const float* __restrict__ read_w1, const float* __restrict__ norm1,
                                   float* __restrict__ out1, int E_rt, float eps) {
    // Per-element accumulation and reduction order are identical to the original
    // scalar kernel (thread t owns i = t, t+256, ...); SE=3072 fully unrolls the
    // loops so loads overlap while every float operation stays in the same order.
    const int E = SE ? SE : E_rt;
    __shared__ float part[2][8];
    const int r = blockIdx.x;
    const int t = threadIdx.x;
    float wr[3], mx[3], rw0[3], rw1[3];
    if (write) {
#pragma unroll
        for (int s = 0; s < 3; ++s) { wr[s] = write[s]; mx[s] = mix[s]; }
    }
    if (NREADS >= 1 && read_w0) {
#pragma unroll
        for (int s = 0; s < 3; ++s) rw0[s] = read_w0[s];
    }
    if (NREADS >= 2 && read_w1) {
#pragma unroll
        for (int s = 0; s < 3; ++s) rw1[s] = read_w1[s];
    }
    float* st_r = streams + (size_t) r * 3 * E;
    const float* up = update ? update + (size_t) r * E : nullptr;
    const float* up2 = update2 ? update2 + (size_t) r * E : nullptr;
    float* o0 = out0 ? out0 + (size_t) r * E : nullptr;
    float* o1 = out1 ? out1 + (size_t) r * E : nullptr;
    float y0r[16], y1r[16];
    float ss0 = 0.f, ss1 = 0.f;
    if constexpr (SE) {
        constexpr int ITERS = SE / 256;
#pragma unroll
        for (int c = 0; c < ITERS; ++c) {
            const int i = t + c * 256;
            float u = 0.f;
            if (write) {
                u = update ? up[i] : 0.f;
                if (update2) u += up2[i];
            }
            float v[3];
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                float x = st_r[(size_t) s * E + i];
                if (write) {
                    x = mx[s] * x + wr[s] * u;
                    st_r[(size_t) s * E + i] = x;
                }
                v[s] = x;
            }
            if (NREADS >= 1 && o0) {
                const float y = rw0[0] * v[0] + rw0[1] * v[1] + rw0[2] * v[2];
                y0r[c] = y;
                ss0 += y * y;
            }
            if (NREADS >= 2 && o1) {
                const float y = rw1[0] * v[0] + rw1[1] * v[1] + rw1[2] * v[2];
                y1r[c] = y;
                ss1 += y * y;
            }
        }
    } else {
        int c = 0;
        for (int i = t; i < E; i += blockDim.x, ++c) {
            float u = 0.f;
            if (write) {
                u = update ? up[i] : 0.f;
                if (update2) u += up2[i];
            }
            float v[3];
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                float x = st_r[(size_t) s * E + i];
                if (write) {
                    x = mx[s] * x + wr[s] * u;
                    st_r[(size_t) s * E + i] = x;
                }
                v[s] = x;
            }
            if (NREADS >= 1 && o0) {
                const float y = rw0[0] * v[0] + rw0[1] * v[1] + rw0[2] * v[2];
                y0r[c] = y;
                ss0 += y * y;
            }
            if (NREADS >= 2 && o1) {
                const float y = rw1[0] * v[0] + rw1[1] * v[1] + rw1[2] * v[2];
                y1r[c] = y;
                ss1 += y * y;
            }
        }
    }
    ss0 = warp_sum(ss0);
    ss1 = warp_sum(ss1);
    if ((t & 31) == 0) {
        part[0][t >> 5] = ss0;
        part[1][t >> 5] = ss1;
    }
    __syncthreads();
    float a = 0.f, b = 0.f;
    for (int i = 0; i < 8; ++i) { a += part[0][i]; b += part[1][i]; }
    const float inv0 = rsqrtf(a / (float) E + eps);
    const float inv1 = rsqrtf(b / (float) E + eps);
    if constexpr (SE) {
        constexpr int ITERS = SE / 256;
        if (NREADS >= 1 && o0 && norm0) {
#pragma unroll
            for (int c = 0; c < ITERS; ++c) {
                const int i = t + c * 256;
                o0[i] = y0r[c] * inv0 * norm0[i];
            }
        }
        if (NREADS >= 2 && o1 && norm1) {
#pragma unroll
            for (int c = 0; c < ITERS; ++c) {
                const int i = t + c * 256;
                o1[i] = y1r[c] * inv1 * norm1[i];
            }
        }
    } else {
        int c = 0;
        if (NREADS >= 1 && o0 && norm0) {
            for (int i = t; i < E; i += blockDim.x, ++c) o0[i] = y0r[c] * inv0 * norm0[i];
        }
        c = 0;
        if (NREADS >= 2 && o1 && norm1) {
            for (int i = t; i < E; i += blockDim.x, ++c) o1[i] = y1r[c] * inv1 * norm1[i];
        }
    }
}

void cuda_check(const char* what) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void f32_gemv(const float* w, const float* x, float* y, int n_in, int n_out, int ncols, int ldx, int ldy,
              cudaStream_t stream) {
    ADD_CUTLASS(f32_gemv_kernel)<<<dim3(n_out, ncols), 256, 0, stream>>>(w, x, y, n_in, n_out, ldx, ldy);
    cuda_check("f32_gemv");
}

void f32_gemv_pair(const float* wa, const float* wb, const float* x, float* ya, float* yb, int n_in, int na, int nb,
                   int ncols, int ldx, int ldy_a, int ldy_b, cudaStream_t stream) {
    if (n_in == 3072)
        ADD_CUTLASS(f32_gemv_pair_kernel)<3072><<<dim3(na + nb, ncols), 256, 0, stream>>>(wa, wb, x, ya, yb, n_in, na, nb, ldx,
                                                                            ldy_a, ldy_b);
    else
        ADD_CUTLASS(f32_gemv_pair_kernel)<0><<<dim3(na + nb, ncols), 256, 0, stream>>>(wa, wb, x, ya, yb, n_in, na, nb, ldx,
                                                                         ldy_a, ldy_b);
    cuda_check("f32_gemv_pair");
}

void stream_step_nemo(float* streams, const float* update, const float* update2, const float* write,
                      const float* mix_diag, const float* read_w0, const float* norm0, float* out0,
                      const float* read_w1, const float* norm1, float* out1, int n_reads, float eps, int rows, int E,
                      cudaStream_t stream) {
    if (E > 4096 || (E & 3) != 0) throw std::runtime_error("stream_step_nemo: bad E");
    if (E == 3072) {
        if (n_reads >= 2)
            ADD_CUTLASS(stream_step_kernel)<2, 3072><<<rows, 256, 0, stream>>>(streams, update, update2, write, mix_diag, read_w0,
                                                                  norm0, out0, read_w1, norm1, out1, E, eps);
        else
            ADD_CUTLASS(stream_step_kernel)<1, 3072><<<rows, 256, 0, stream>>>(streams, update, update2, write, mix_diag, read_w0,
                                                                  norm0, out0, read_w1, norm1, out1, E, eps);
    } else if (n_reads >= 2) {
        ADD_CUTLASS(stream_step_kernel)<2, 0><<<rows, 256, 0, stream>>>(streams, update, update2, write, mix_diag, read_w0, norm0,
                                                           out0, read_w1, norm1, out1, E, eps);
    } else {
        ADD_CUTLASS(stream_step_kernel)<1, 0><<<rows, 256, 0, stream>>>(streams, update, update2, write, mix_diag, read_w0, norm0,
                                                           out0, read_w1, norm1, out1, E, eps);
    }
    cuda_check("stream_step_nemo");
}

}  // namespace nemo

namespace nemo {

namespace {

__global__ void draft_conv_kernel(const float* __restrict__ x, const float* __restrict__ dyn,
                                  const float* __restrict__ base, float* __restrict__ y, int rows, int H,
                                  int group, int taps, int side, int block_size) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (ch >= H || r >= rows) return;
    const int groups = H / group;
    const int g = ch / group;
    const int ld = 2 * taps * groups;
    const int r_mod = r % block_size;
    float acc = 0.f;
    for (int tap = 0; tap < taps; ++tap) {
        if (r_mod < tap) break;
        const float xv = x[(size_t) (r - tap) * H + ch];
        const float w = base[(size_t) (side * taps + tap) * H + ch] +
                        dyn[(size_t) r * ld + (size_t) side * taps * groups + (size_t) tap * groups + g];
        acc = fmaf(w, xv, acc);
    }
    y[(size_t) r * H + ch] = acc;
}

__global__ void draft_conv_add_kernel(const float* __restrict__ x, const float* __restrict__ dyn,
                                      const float* __restrict__ base, float* __restrict__ residual, int rows, int H,
                                      int group, int taps, int side, int block_size) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (ch >= H || r >= rows) return;
    const int groups = H / group;
    const int g = ch / group;
    const int ld = 2 * taps * groups;
    const int r_mod = r % block_size;
    float acc = 0.f;
    for (int tap = 0; tap < taps; ++tap) {
        if (r_mod < tap) break;
        const float xv = x[(size_t) (r - tap) * H + ch];
        const float w = base[(size_t) (side * taps + tap) * H + ch] +
                        dyn[(size_t) r * ld + (size_t) side * taps * groups + (size_t) tap * groups + g];
        acc = fmaf(w, xv, acc);
    }
    residual[(size_t) r * H + ch] += acc;
}

__global__ void draft_swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                    float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float s = g / (1.0f + expf(-g));
    out[i] = s * up[i];
}

__global__ void row_argmax_part_kernel(const float* __restrict__ logits, int vocab, int row, int parts,
                                       float* __restrict__ pv, int32_t* __restrict__ pi) {
    const int p = blockIdx.x;
    const int t = threadIdx.x;
    const int chunk = ((vocab + parts - 1) / parts + 3) & ~3;
    const int lo = p * chunk;
    const int hi = min(vocab, lo + chunk);
    const float* rowp = logits + (size_t) row * vocab;
    float bv = -INFINITY;
    int bi = INT_MAX;
    const float4* rowv = reinterpret_cast<const float4*>(rowp);
    const int lo4 = lo >> 2, hi4 = hi >> 2;
    for (int i = lo4 + t; i < hi4; i += blockDim.x) {
        const float4 v = rowv[i];
        const int i0 = i << 2;
        if (v.x > bv || (v.x == bv && i0 < bi)) { bv = v.x; bi = i0; }
        if (v.y > bv || (v.y == bv && i0 + 1 < bi)) { bv = v.y; bi = i0 + 1; }
        if (v.z > bv || (v.z == bv && i0 + 2 < bi)) { bv = v.z; bi = i0 + 2; }
        if (v.w > bv || (v.w == bv && i0 + 3 < bi)) { bv = v.w; bi = i0 + 3; }
    }
    for (int i = (hi4 << 2) + t; i < hi; i += blockDim.x) {
        const float v = rowp[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    const int lane = t & 31, warp = t >> 5;
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (blockDim.x + 31) / 32;
        bv = lane < nw ? sv[lane] : -INFINITY;
        bi = lane < nw ? si[lane] : INT_MAX;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            pv[(size_t) row * parts + p] = bv;
            pi[(size_t) row * parts + p] = bi;
        }
    }
}

__global__ void row_argmax_final_kernel(const float* __restrict__ pv, const int32_t* __restrict__ pi, int parts,
                                        int32_t* __restrict__ out) {
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    float bv = -INFINITY;
    int bi = INT_MAX;
    for (int i = t; i < parts; i += blockDim.x) {
        const float v = pv[(size_t) row * parts + i];
        const int idx = pi[(size_t) row * parts + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    const int lane = t & 31, warp = t >> 5;
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (blockDim.x + 31) / 32;
        bv = lane < nw ? sv[lane] : -INFINITY;
        bi = lane < nw ? si[lane] : INT_MAX;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out[row] = bi;
    }
}

__device__ __forceinline__ int q8_load_i32(const uint8_t* p) {
    const uint32_t a = *reinterpret_cast<const uint16_t*>(p);
    const uint32_t b = *reinterpret_cast<const uint16_t*>(p + 2);
    return (int) (a | (b << 16));
}

__device__ __forceinline__ void q8_mma_s8(int (&d)[4], int a0, int a1, int a2, int a3,
                                          uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
#else
    d[0] = d[1] = d[2] = d[3] = 0;
#endif
}

template <int NT>
__global__ void __launch_bounds__(256) draft_q4_gemm_kernel(const uint8_t* __restrict__ w,
                                                           const uint8_t* __restrict__ xq,
                                                           float* __restrict__ y, int n_in, int n_out, int ncols) {
    // Weights: 4-bit codes [n_out][n_in / 64][8 words], then fp16 scales [n_out][n_in / 32]. A warp takes 64 values of
    // 16 rows at a time; word 2 t + h has thread t's values of half h, see quantize_plane.
    constexpr int kXB = 36;   // Q8_1 block: half2 ds + 32 int8
    const int row0 = (int) blockIdx.x * 16;
    const int nb = n_in >> 5, words = n_in >> 3;
    const uint32_t* codes = reinterpret_cast<const uint32_t*>(w);
    const uint32_t* scales = codes + (size_t) n_out * words;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int f = 0; f < 4; ++f) acc[nt][f] = 0.f;
    const uint2* ca = reinterpret_cast<const uint2*>(codes + (size_t) (row0 + g) * words) + t;
    const uint2* cb = reinterpret_cast<const uint2*>(codes + (size_t) (row0 + g + 8) * words) + t;
    const uint32_t* sa = scales + (size_t) (row0 + g) * (nb / 2);
    const uint32_t* sb = scales + (size_t) (row0 + g + 8) * (nb / 2);
    for (int p = warp; p < nb / 2; p += 8) {
        const uint2 wa = ca[4 * p], wb = cb[4 * p];
        const uint32_t da2 = sa[p], db2 = sb[p];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int kbx = 2 * p + h;
            const uint32_t va = h ? wa.y : wa.x, vb = h ? wb.y : wb.x;
            // A code in the high half of a byte is 16 times its value.
            const int a0 = (int) ((va << 4) & 0xf0f0f0f0u), a2 = (int) (va & 0xf0f0f0f0u);
            const int a1 = (int) ((vb << 4) & 0xf0f0f0f0u), a3 = (int) (vb & 0xf0f0f0f0u);
            const uint16_t da_h = (uint16_t) (da2 >> (16 * h)), db_h = (uint16_t) (db2 >> (16 * h));
            const float da = __half2float(*reinterpret_cast<const __half*>(&da_h)) * 0.0625f;
            const float db = __half2float(*reinterpret_cast<const __half*>(&db_h)) * 0.0625f;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int cbcol = 8 * nt;
                if (cbcol >= ncols) continue;
                const int cg = cbcol + g;
                const uint8_t* xb = cg < ncols ? xq + ((size_t) cg * nb + kbx) * kXB : nullptr;
                const uint32_t b0 = xb ? (uint32_t) *reinterpret_cast<const int*>(xb + 4 + 4 * t) : 0u;
                const uint32_t b1 = xb ? (uint32_t) *reinterpret_cast<const int*>(xb + 4 + 16 + 4 * t) : 0u;
                const int c0 = min(cbcol + 2 * t, ncols - 1);
                const int c1 = min(cbcol + 2 * t + 1, ncols - 1);
                const uint8_t* xs0 = xq + ((size_t) c0 * nb + kbx) * kXB;
                const uint8_t* xs1 = xq + ((size_t) c1 * nb + kbx) * kXB;
                const float dx0 = __low2float(*reinterpret_cast<const __half2*>(xs0));
                const float dx1 = __low2float(*reinterpret_cast<const __half2*>(xs1));
                int si[4];
                q8_mma_s8(si, a0, a1, a2, a3, b0, b1);
                acc[nt][0] += da * dx0 * float(si[0]);
                acc[nt][1] += da * dx1 * float(si[1]);
                acc[nt][2] += db * dx0 * float(si[2]);
                acc[nt][3] += db * dx1 * float(si[3]);
            }
        }
    }
    __shared__ float sm[8][NT][32][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int f = 0; f < 4; ++f) sm[warp][nt][lane][f] = acc[nt][f];
    __syncthreads();
    if (warp < NT) {
        const int nt = warp;
        if (8 * nt < ncols) {
            float v[4];
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                float s0 = 0.f;
#pragma unroll
                for (int w = 0; w < 8; ++w) s0 += sm[w][nt][lane][f];
                v[f] = s0;
            }
            const int cbcol = 8 * nt;
            const int ra = row0 + g, rb = row0 + g + 8;
            const int c0 = cbcol + 2 * t, c1 = c0 + 1;
            if (c0 < ncols) {
                if (ra < n_out) y[(size_t) c0 * n_out + ra] = v[0];
                if (rb < n_out) y[(size_t) c0 * n_out + rb] = v[2];
            }
            if (c1 < ncols) {
                if (ra < n_out) y[(size_t) c1 * n_out + ra] = v[1];
                if (rb < n_out) y[(size_t) c1 * n_out + rb] = v[3];
            }
        }
    }
}

__global__ void draft_attn_prep_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                       const float* __restrict__ v, const float* __restrict__ qw,
                                       const float* __restrict__ kw, int rows, int n_head, int n_kv,
                                       const int32_t* __restrict__ pos3, int pos0, int cap, int rope,
                                       float theta, float eps, float* __restrict__ q_out,
                                       uint16_t* __restrict__ k_cache, uint16_t* __restrict__ v_cache) {
    constexpr int HD = 128;
    const int unit = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    if (row >= rows || unit >= n_head + n_kv) return;
    const bool is_q = unit < n_head;
    const int head = is_q ? unit : unit - n_head;
    const float* src = is_q ? q + ((size_t) row * n_head + head) * HD
                            : k + ((size_t) row * n_kv + head) * HD;
    const float* w = is_q ? qw : kw;
    const int32_t pos = pos3 ? pos3[(size_t) row * 3] : pos0 + row;
    float vv[4], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        vv[j] = src[d];
        ss = fmaf(vv[j], vv[j], ss);
    }
    ss = warp_sum(ss);
    const float inv = rsqrtf(ss / (float) HD + eps);
    float nrm[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        nrm[j] = w[d] * (vv[j] * inv);
    }
    float out[4];
    if (rope) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            const int i = d & 63;
            const float ang = (float) pos / powf(theta, (float) (2 * i) / (float) HD);
            float sn, cs;
            sincosf(ang, &sn, &cs);
            const int jp = d < 64 ? j + 2 : j - 2;
            const float partner = nrm[jp];
            const float rot = d < 64 ? -partner : partner;
            out[j] = nrm[j] * cs + rot * sn;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = nrm[j];
    }
    if (is_q) {
        float* dst = q_out + ((size_t) row * n_head + head) * HD;
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = out[j];
        return;
    }
    const int cell = (int) (((long long) pos0 + row) % cap);
    uint16_t* kd = k_cache + ((size_t) cell * n_kv + head) * HD;
    uint16_t* vd = v_cache + ((size_t) cell * n_kv + head) * HD;
    const float* vs = v + ((size_t) row * n_kv + head) * HD;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        reinterpret_cast<__half*>(kd)[d] = __float2half_rn(out[j]);
        reinterpret_cast<__half*>(vd)[d] = __float2half_rn(vs[d]);
    }
}

}  // namespace

void draft_conv(const float* x, const float* dyn, const float* base, float* y, int rows, int H, int group,
                int taps, int side, int block_size, cudaStream_t stream) {
    draft_conv_kernel<<<dim3((H + 255) / 256, rows), 256, 0, stream>>>(x, dyn, base, y, rows, H, group, taps,
                                                                       side, block_size);
    cuda_check("draft_conv");
}

void draft_conv_add(const float* x, const float* dyn, const float* base, float* residual, int rows, int H, int group,
                    int taps, int side, int block_size, cudaStream_t stream) {
    draft_conv_add_kernel<<<dim3((H + 255) / 256, rows), 256, 0, stream>>>(x, dyn, base, residual, rows, H, group,
                                                                           taps, side, block_size);
    cuda_check("draft_conv_add");
}

void draft_swiglu(const float* gate, const float* up, float* out, int64_t n, cudaStream_t stream) {
    const int blocks = (int) ((n + 255) / 256);
    draft_swiglu_kernel<<<blocks, 256, 0, stream>>>(gate, up, out, n);
    cuda_check("draft_swiglu");
}

static __global__ void copy_words_kernel(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (4 * i + 3 < n) {
        ((uint4*) dst)[i] = ((const uint4*) src)[i];
    } else {
        for (size_t j = 4 * i; j < n; ++j) dst[j] = src[j];
    }
}

void copy_words(void* dst, const void* src, size_t n, cudaStream_t stream) {
    const int blocks = (int) ((n + 1023) / 1024);
    copy_words_kernel<<<blocks, 256, 0, stream>>>((uint32_t*) dst, (const uint32_t*) src, n);
    cuda_check("copy_words");
}

void row_argmax(const float* logits, int rows, int vocab, int32_t* out, float* scratch_vals,
                int32_t* scratch_idx, cudaStream_t stream) {
    const int parts = kRowArgmaxParts;
    for (int r = 0; r < rows; ++r)
        row_argmax_part_kernel<<<parts, 256, 0, stream>>>(logits, vocab, r, parts, scratch_vals, scratch_idx);
    row_argmax_final_kernel<<<rows, 64, 0, stream>>>(scratch_vals, scratch_idx, parts, out);
    cuda_check("row_argmax");
}

void draft_q4_gemm(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, cudaStream_t stream) {
    if ((n_in & 63) != 0 || (n_out & 15) != 0 || ncols < 1 || ncols > 16)
        throw std::runtime_error("draft_q4_gemm: bad shape");
    const int gx = (n_out + 15) / 16;
    if (ncols <= 8) {
        draft_q4_gemm_kernel<1><<<gx, 256, 0, stream>>>((const uint8_t*) w, (const uint8_t*) xq, y, n_in, n_out,
                                                       ncols);
    } else {
        draft_q4_gemm_kernel<2><<<gx, 256, 0, stream>>>((const uint8_t*) w, (const uint8_t*) xq, y, n_in, n_out,
                                                       ncols);
    }
    cuda_check("draft_q4_gemm");
}

void draft_attn_prep(const float* q, const float* k, const float* v, const float* qw, const float* kw,
                     int rows, int n_head, int n_kv, const int32_t* pos3, int pos0, int cap, bool rope,
                     float theta, float eps, float* q_out, uint16_t* k_cache, uint16_t* v_cache,
                     cudaStream_t stream) {
    draft_attn_prep_kernel<<<dim3(n_head + n_kv, rows), 32, 0, stream>>>(
        q, k, v, qw, kw, rows, n_head, n_kv, pos3, pos0, cap, rope ? 1 : 0, theta, eps, q_out, k_cache, v_cache);
    cuda_check("draft_attn_prep");
}

}  // namespace nemo
