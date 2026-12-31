#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace nemo {

// y[col][row] = W[row] . x[col] for ncols columns; columns of x are ldx floats apart,
// rows of y are ldy floats apart.
void f32_gemv(const float* w, const float* x, float* y, int n_in, int n_out, int ncols, int ldx, int ldy,
              cudaStream_t stream);

// Two F32 GEMVs sharing the same input x in one launch (SSM alpha + beta): writes
// ya[col][0..na-1] and yb[col][0..nb-1] with strides ldy_a / ldy_b.
void f32_gemv_pair(const float* wa, const float* wb, const float* x, float* ya, float* yb, int n_in, int na, int nb,
                   int ncols, int ldx, int ldy_a, int ldy_b, cudaStream_t stream);

// Copies `n` 32-bit words between VRAM and pinned host memory from a kernel: a small copy that must not queue behind the
// expert blobs on the copy engines.
void copy_words(void* dst, const void* src, size_t n, cudaStream_t stream);

// Wide residual step with the already-processed GGUF hyper-connection weights:
//   streams[r][s][i] = mix[s] * streams[r][s][i] + write[s] * (update[r][i] + update2[r][i])
// then up to two reads through RMS norm:
//   out[r][i] = rms(sum_s read_w[s] * streams[r][s][i]) * norm[i].
// streams is [rows][3][E], updates/reads/outputs are [rows][E].
void stream_step_nemo(float* streams, const float* update, const float* update2, const float* write,
                      const float* mix_diag, const float* read_w0, const float* norm0, float* out0,
                      const float* read_w1, const float* norm1, float* out1, int n_reads, float eps, int rows, int E,
                      cudaStream_t stream);

}  // namespace nemo

namespace nemo {

// ---- DFlash2 draft helpers ----

// Grouped dynamic causal convolution along a block's rows (DFlash2).
// x, y: [rows][H] fp32; dyn: [rows][2][taps][H/group] fp32; base: [2][taps][H] fp32.
// side 0 computes y = conv(x); y may alias nothing. rows are indexed modulo block_size.
void draft_conv(const float* x, const float* dyn, const float* base, float* y, int rows, int H, int group,
                int taps, int side, int block_size, cudaStream_t stream);

// y = x + conv(residual) where x is the sublayer output and residual is updated in place.
void draft_conv_add(const float* x, const float* dyn, const float* base, float* residual, int rows, int H, int group,
                    int taps, int side, int block_size, cudaStream_t stream);

// out = silu(gate) * up elementwise.
void draft_swiglu(const float* gate, const float* up, float* out, int64_t n, cudaStream_t stream);

// Row-wise argmax of logits [rows][vocab] (ties to the lowest token id).
// scratch_vals/idx hold rows * kRowArgmaxParts partials (float/int32).
constexpr int kRowArgmaxParts = 64;
void row_argmax(const float* logits, int rows, int vocab, int32_t* out, float* scratch_vals,
                int32_t* scratch_idx, cudaStream_t stream);

// Fast 4-bit weight x Q8_1 activation GEMM for the DFlash2 block (ncols <= 16).
// Uses one full m16n8k32 int8 MMA per 32-element block (used only by the drafter, whose tokens are
// verified).
void draft_q4_gemm(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, cudaStream_t stream);

// DFlash2 Q/K RMSNorm (head_dim 128) + optional NeoX RoPE + KV ring store.
// q: [rows][n_head][128] fp32; k,v: [rows][n_kv][128] fp32; q_out fp32 [rows][n_head][128];
// k_cache,v_cache fp16 rings [cap][n_kv][128]. Positions come from pos3[rows][3].
void draft_attn_prep(const float* q, const float* k, const float* v, const float* qw, const float* kw,
                     int rows, int n_head, int n_kv, const int32_t* pos3, int pos0, int cap, bool rope,
                     float theta, float eps, float* q_out, uint16_t* k_cache, uint16_t* v_cache,
                     cudaStream_t stream);

}  // namespace nemo
