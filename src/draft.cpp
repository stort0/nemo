#include "draft.hpp"

#include "nemo_ops.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/row_norm.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace nemo {

namespace {

namespace bk = basalt::kernels;

struct DraftTiming {
    double embed = 0, layers = 0, head = 0, logprobs = 0, path = 0, sync = 0, commit = 0;
    int64_t calls = 0, commits = 0, commit_rows = 0;
    bool on = false;
};
static DraftTiming g_dt;
static bool g_dt_init = []() {
    g_dt.on = std::getenv("NEMO_TIMING") != nullptr;
    return true;
}();
static inline double dn_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void print_draft_timing() {
    if (!g_dt.on || (!g_dt.calls && !g_dt.commits)) return;
    std::fprintf(stderr,
                 "DRAFT_TIMING calls=%lld embed=%.1f layers=%.1f head=%.1f logprobs=%.1f path=%.1f sync=%.1f | "
                 "commits=%lld rows=%lld commit=%.1f\n",
                 (long long) g_dt.calls, g_dt.embed, g_dt.layers, g_dt.head, g_dt.logprobs, g_dt.path, g_dt.sync,
                 (long long) g_dt.commits, (long long) g_dt.commit_rows, g_dt.commit);
}

size_t align_up(size_t x, size_t a) { return (x + a - 1) / a * a; }

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

void cuda_chk(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

static inline void draft_sync_spin(cudaStream_t st) {
    cudaError_t e;
    while ((e = cudaStreamQuery(st)) == cudaErrorNotReady) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }
    cuda_chk(e, "draft sync");
}

struct StEntry {
    uint64_t off = 0;
    uint64_t len = 0;
    bool present = false;
};

// Minimal reader for safetensors' JSON header: only names and data offsets.
StEntry st_find(const std::string& hdr, const std::string& name) {
    const std::string pat = "\"" + name + "\"";
    const size_t p = hdr.find(pat);
    if (p == std::string::npos) return {};
    size_t q = hdr.find("\"dtype\"", p);
    if (q == std::string::npos || q > p + 512) return {};
    size_t b = hdr.find('[', hdr.find("\"data_offsets\"", p));
    size_t comma = hdr.find(',', b);
    size_t e = hdr.find(']', b);
    if (b == std::string::npos || comma == std::string::npos || e == std::string::npos || comma > e) return {};
    StEntry out;
    out.off = std::strtoull(hdr.c_str() + b + 1, nullptr, 10);
    out.len = std::strtoull(hdr.c_str() + comma + 1, nullptr, 10) - out.off;
    out.present = true;
    return out;
}

// Bytes of a 4-bit matrix: codes [n_out][n_in / 64][8 words], then fp16 scales [n_out][n_in / 32].
size_t plane_bytes(int n_in, int n_out) { return (size_t) n_out * (size_t) (n_in / 32) * 18; }

// Quantizes row-major BF16 [n_out][n_in], one scale per 32 values. Of 64 values, word 2 t + h has the values 4 t .. 4 t + 3
// of half h in the low halves of its bytes and the values 16 + 4 t .. in the high halves (the tensor core's fragments).
void quantize_plane_range(const uint16_t* src, int n_in, int n_out, int r0, int r1, uint8_t* dst) {
    const int nb = n_in / 32;
    uint16_t* scales = reinterpret_cast<uint16_t*>(dst + (size_t) n_out * n_in / 2);
    for (int r = r0; r < r1; ++r) {
        const uint16_t* srow = src + (size_t) r * n_in;
        uint8_t* crow = dst + (size_t) r * n_in / 2;
        uint16_t* scrow = scales + (size_t) r * nb;
        for (int b = 0; b < nb; ++b) {
            float x[32], amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                x[i] = bf16_to_f32(srow[(size_t) b * 32 + i]);
                amax = std::max(amax, std::fabs(x[i]));
            }
            // The scale (either sign: codes reach -8 but only +7) with the least squared error.
            float best = -1.0f, d = 0.0f;
            int8_t o[32] = {};
            for (int c = 0; amax > 0.0f && c < 2 * 14; ++c) {
                const float id = (c & 1 ? -1.0f : 1.0f) * (6.0f + 0.25f * (float) (c >> 1)) / amax;
                float xq = 0.0f, qq = 0.0f;
                int8_t q[32];
                for (int i = 0; i < 32; ++i) {
                    q[i] = (int8_t) std::clamp((int) std::lrintf(x[i] * id), -8, 7);
                    xq += x[i] * (float) q[i];
                    qq += (float) (q[i] * q[i]);
                }
                if (qq > 0.0f && xq * xq / qq > best) {   // error of the best scale = |x|^2 - xq^2 / qq
                    best = xq * xq / qq;
                    d = xq / qq;
                    std::copy(q, q + 32, o);
                }
            }
            scrow[b] = basalt::kernels::f16_from_f32(d);
            uint8_t* to = crow + (size_t) (b / 2) * 32 + (size_t) (b % 2) * 4;
            for (int t = 0; t < 4; ++t)
                for (int j = 0; j < 4; ++j) to[8 * t + j] = (uint8_t) ((o[4 * t + j] & 15) | (o[16 + 4 * t + j] & 15) << 4);
        }
    }
}

void quantize_plane(const uint16_t* src, int n_in, int n_out, uint8_t* dst) {
    const int n_threads = (int) std::max<unsigned>(1, std::min<unsigned>(8, std::thread::hardware_concurrency()));
    if ((int64_t) n_out * n_in < 131072 || n_threads <= 1) {
        quantize_plane_range(src, n_in, n_out, 0, n_out, dst);
        return;
    }
    std::vector<std::thread> th;
    th.reserve((size_t) n_threads);
    for (int t = 0; t < n_threads; ++t) {
        const int r0 = (int) ((int64_t) n_out * t / n_threads);
        const int r1 = (int) ((int64_t) n_out * (t + 1) / n_threads);
        th.emplace_back([&, r0, r1]() { quantize_plane_range(src, n_in, n_out, r0, r1, dst); });
    }
    for (auto& w : th) w.join();
}

}  // namespace

void DraftModel::destroy() {
    print_draft_timing();
    for (void* p : dev_allocs) cudaFree(p);
    dev_allocs.clear();
    auto hfree = [](auto*& p) {
        if (p) { cudaFreeHost((void*) p); p = nullptr; }
    };
    hfree(ids_host);
    hfree(conf_host);
    hfree(pos_host);
    hfree(block_pos_host);
    hfree(tok_host);
    hfree(emb_host);
    active = false;
    weight_bytes = 0;
    scratch_bytes = 0;
    max_rows_ = 0;
    ring_valid_from_ = 0;
}

void* DraftModel::alloc_dev(size_t bytes) {
    if (bytes == 0) bytes = 16;
    void* p = nullptr;
    cuda_chk(cudaMalloc(&p, bytes), "draft cudaMalloc");
    cuda_chk(cudaMemset(p, 0, bytes), "draft cudaMemset");
    dev_allocs.push_back(p);
    return p;
}

bool DraftModel::load(const std::string& dir, const uint16_t* target_embed, const void* target_head,
                      int target_head_type, int context, int max_rows, cudaStream_t stream, std::string& err) {
    (void) stream;
    try {
        max_rows_ = std::max(1, max_rows);
        const std::string path = dir + "/model.safetensors";
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open " + path; return false; }
        struct stat st {};
        if (fstat(fd, &st) != 0) { close(fd); err = "cannot stat " + path; return false; }
        const size_t fsize = (size_t) st.st_size;
        uint8_t* map = (uint8_t*) mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (map == MAP_FAILED) { err = "cannot mmap " + path; return false; }
        struct Unmap {
            uint8_t* p;
            ~Unmap() { if (p && p != MAP_FAILED) munmap(p, fsize); }
            size_t fsize;
        } unmapper{map, fsize};

        if (fsize < 8) { err = "safetensors file too short"; return false; }
        uint64_t hlen = 0;
        std::memcpy(&hlen, map, 8);
        if (hlen > fsize - 8 || hlen > (1ull << 24)) { err = "bad safetensors header"; return false; }
        const std::string hdr((const char*) map + 8, (size_t) hlen);
        const size_t data0 = 8 + (size_t) hlen;

        auto entry = [&](const std::string& name, uint64_t expect_elems) -> const uint16_t* {
            StEntry e = st_find(hdr, name);
            if (!e.present) throw std::runtime_error("missing draft tensor " + name);
            if (e.len != expect_elems * 2) throw std::runtime_error("size mismatch for draft tensor " + name);
            if (data0 + e.off + e.len > fsize) throw std::runtime_error("truncated draft tensor " + name);
            return (const uint16_t*) (map + data0 + e.off);
        };
        auto load_q4 = [&](const std::string& name, int nin, int nout) -> Mat {
            const uint16_t* src = entry(name, (uint64_t) nin * (uint64_t) nout);
            if (nin % 64 != 0 || nout % 16 != 0)
                throw std::runtime_error("draft matrix shape not aligned: " + name);
            const size_t qbytes = plane_bytes(nin, nout);
            std::vector<uint8_t> q(qbytes);
            quantize_plane(src, nin, nout, q.data());
            Mat m;
            m.dev = alloc_dev(qbytes);
            m.n_in = nin;
            m.n_out = nout;
            cuda_chk(cudaMemcpy(m.dev, q.data(), qbytes, cudaMemcpyHostToDevice), "draft weight H2D");
            weight_bytes += qbytes;
            return m;
        };
        auto load_f32 = [&](const std::string& name, uint64_t elems) -> const float* {
            const uint16_t* src = entry(name, elems);
            std::vector<float> v((size_t) elems);
            for (uint64_t i = 0; i < elems; ++i) v[(size_t) i] = bf16_to_f32(src[i]);
            float* d = (float*) alloc_dev((size_t) elems * 4);
            cuda_chk(cudaMemcpy(d, v.data(), (size_t) elems * 4, cudaMemcpyHostToDevice), "draft vector H2D");
            weight_bytes += (size_t) elems * 4;
            return d;
        };
        auto load_bf16 = [&](const std::string& name, uint64_t elems, uint64_t kept) -> const uint16_t* {
            const uint16_t* src = entry(name, elems);
            elems = kept;
            uint16_t* d = (uint16_t*) alloc_dev((size_t) elems * 2);
            cuda_chk(cudaMemcpy(d, src, (size_t) elems * 2, cudaMemcpyHostToDevice), "draft bf16 H2D");
            weight_bytes += (size_t) elems * 2;
            return d;
        };

        std::fprintf(stderr, "nemo: loading dflash2 drafter...\n");
        std::fflush(stderr);

        embed_bf16 = target_embed;
        head_w = target_head;
        head_type = target_head_type;

        const uint64_t H = kHidden;
        fc = load_q4("fc.weight", kTaps * kHidden, kHidden);
        hidden_proj = load_q4("candidate_selector.hidden_projection.weight", kHidden, kRank);
        hidden_norm = load_f32("hidden_norm.weight", H);
        norm_w = load_f32("norm.weight", H);
        pred_cb = load_bf16("candidate_selector.predecessor_codebook", (uint64_t) kVocab * kRank, (uint64_t) kVocab * kRank);
        succ_cb = load_bf16("candidate_selector.successor_codebook", (uint64_t) kVocab * kRank, (uint64_t) kDraftVocab * kRank);

        const int qdim = kHeads * kHeadDim;
        const int kvdim = kKvHeads * kHeadDim;
        for (int l = 0; l < kLayers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            Layer& L = layers[l];
            L.q = load_q4(p + "self_attn.q_proj.weight", kHidden, qdim);
            L.k = load_q4(p + "self_attn.k_proj.weight", kHidden, kvdim);
            L.v = load_q4(p + "self_attn.v_proj.weight", kHidden, kvdim);
            L.o = load_q4(p + "self_attn.o_proj.weight", qdim, kHidden);
            L.gate = load_q4(p + "mlp.gate_proj.weight", kHidden, kFfn);
            L.up = load_q4(p + "mlp.up_proj.weight", kHidden, kFfn);
            L.down = load_q4(p + "mlp.down_proj.weight", kFfn, kHidden);
            L.conv_a = load_q4(p + "attention_conv.kernel_projection.weight", kHidden, kDyn);
            L.conv_f = load_q4(p + "mlp_conv.kernel_projection.weight", kHidden, kDyn);
            L.in_norm = load_f32(p + "input_layernorm.weight", H);
            L.post_norm = load_f32(p + "post_attention_layernorm.weight", H);
            L.q_norm = load_f32(p + "self_attn.q_norm.weight", (uint64_t) kHeadDim);
            L.k_norm = load_f32(p + "self_attn.k_norm.weight", (uint64_t) kHeadDim);
            L.base_a = load_f32(p + "attention_conv.base_kernel", (uint64_t) 2 * kConvTaps * kHidden);
            L.base_f = load_f32(p + "mlp_conv.base_kernel", (uint64_t) 2 * kConvTaps * kHidden);
        }

        // Ring capacities: the active span is bounded by both the attention window and the context.
        const int eff_ctx = std::max(context, kBlock);
        int max_cap = 0;
        for (int l = 0; l < kLayers; ++l) {
            const int span = (l == kLayers - 1) ? 16384 : 4096;
            const int active_span = std::min(span, eff_ctx);
            Layer& L = layers[l];
            L.ring_cap = (int) align_up((size_t) active_span + kBlock, 128);
            max_cap = std::max(max_cap, L.ring_cap);
            const size_t plane = (size_t) L.ring_cap * kKvHeads * kHeadDim * 2;
            L.ring_k = (uint16_t*) alloc_dev(plane);
            L.ring_v = (uint16_t*) alloc_dev(plane);
            weight_bytes += 2 * plane;
        }

        // Scratch.
        const size_t tap_elems = (size_t) max_rows_ * kTaps * kHidden;
        const size_t pos_cap = (size_t) std::max(max_rows_, kBlock);
        tap_buf = (float*) alloc_dev(tap_elems * 4);
        ctx_fc = (float*) alloc_dev((size_t) max_rows_ * kHidden * 4);
        ctx_norm = (float*) alloc_dev((size_t) max_rows_ * kHidden * 4);
        ctx_k = (float*) alloc_dev((size_t) max_rows_ * kvdim * 4);
        ctx_v = (float*) alloc_dev((size_t) max_rows_ * kvdim * 4);
        pos3 = (int32_t*) alloc_dev(pos_cap * 3 * 4);

        const size_t xq_a = bk::native_q8_1_bytes(kTaps * kHidden, max_rows_);
        const size_t xq_b = bk::native_q8_1_bytes(kFfn, kBlock);
        const size_t xq_c = bk::native_q8_1_bytes(kHidden, kBlock);
        const size_t xq_d = bk::native_q8_1_bytes(kHidden, max_rows_);
        xq_bytes = std::max({xq_a, xq_b, xq_c, xq_d});
        xq = (uint8_t*) alloc_dev(xq_bytes);

        x = (float*) alloc_dev((size_t) kBlock * kHidden * 4);
        xn = (float*) alloc_dev((size_t) kBlock * kHidden * 4);
        dyn = (float*) alloc_dev((size_t) kBlock * kDyn * 4);
        conv_y = (float*) alloc_dev((size_t) kBlock * kHidden * 4);
        tmp = (float*) alloc_dev((size_t) kBlock * kHidden * 4);
        q = (float*) alloc_dev((size_t) kBlock * qdim * 4);
        k = (float*) alloc_dev((size_t) kBlock * kvdim * 4);
        v = (float*) alloc_dev((size_t) kBlock * kvdim * 4);
        qo = (float*) alloc_dev((size_t) kBlock * qdim * 4);
        attn = (float*) alloc_dev((size_t) kBlock * qdim * 4);
        h = (float*) alloc_dev((size_t) kBlock * kFfn * 4);
        gate = (float*) alloc_dev((size_t) kBlock * kFfn * 4);
        up = (float*) alloc_dev((size_t) kBlock * kFfn * 4);
        dnorm = (float*) alloc_dev((size_t) kMaxDrafts * kHidden * 4);
        dlogits = (float*) alloc_dev((size_t) kMaxDrafts * kDraftVocab * 4);
        dsel = (float*) alloc_dev((size_t) kMaxDrafts * kRank * 4);
        dlp = (float*) alloc_dev((size_t) kMaxDrafts * bk::kLogprobStride * 4);
        dlp_scratch = (float*) alloc_dev(bk::row_logprobs_scratch_floats(kMaxDrafts, kDraftVocab) * 4);
        dattn_scratch_floats = bk::gqa_decode_scratch_floats(max_cap, kBlock, kHeads, kHeadDim);
        dattn_scratch = (float*) alloc_dev(dattn_scratch_floats * 4);
        tok_dev = (int32_t*) alloc_dev((size_t) kBlock * 4);
        ids_dev = (int32_t*) alloc_dev((size_t) kMaxDrafts * 4);
        conf_dev = (float*) alloc_dev((size_t) kMaxDrafts * 4);

        cuda_chk(cudaMallocHost((void**) &ids_host, (size_t) kMaxDrafts * 4), "draft host alloc");
        cuda_chk(cudaMallocHost((void**) &conf_host, (size_t) kMaxDrafts * 4), "draft host alloc");
        cuda_chk(cudaMallocHost((void**) &pos_host, pos_cap * 3 * 4), "draft host alloc");
        cuda_chk(cudaMallocHost((void**) &block_pos_host, (size_t) kBlock * 3 * 4), "draft host alloc");
        cuda_chk(cudaMallocHost((void**) &tok_host, (size_t) kBlock * 4), "draft host alloc");
        cuda_chk(cudaMallocHost((void**) &emb_host, (size_t) kBlock * kHidden * 4), "draft host alloc");

        scratch_bytes = (size_t) tap_elems * 4 + (size_t) max_rows_ * kHidden * 8 + (size_t) max_rows_ * kvdim * 8 +
                        (size_t) kBlock * (8 * kHidden + kDyn + qdim * 3 + kvdim * 2 + 3 * kFfn) * 4 +
                        (size_t) kMaxDrafts * (kDraftVocab + kHidden + 2 * kRank) * 4;
        active = true;
        std::fprintf(stderr, "nemo: dflash2 loaded (weights+rings %.1f MiB, scratch %.1f MiB)\n",
                     (double) (weight_bytes / (1 << 20)), (double) (scratch_bytes / (1 << 20)));
        std::fflush(stderr);
        return true;
    } catch (const std::exception& e) {
        err = std::string("draft load: ") + e.what();
        return false;
    }
}

bool DraftModel::commit_taps(const float* taps_dev, int rows, int64_t pos0, cudaStream_t stream, std::string& err) {
    (void) err;
    if (!active || rows <= 0) return true;
    try {
        const double tc0 = g_dt.on ? dn_ms() : 0.0;
        if (rows > max_rows_) throw std::runtime_error("commit_taps: too many rows");
        auto gemm_rows = [&](const Mat& m, const uint8_t* xq_ptr, float* y, int n_in, int n_out) {
            const size_t xstride = bk::native_q8_1_bytes(n_in, 1);
            for (int c0 = 0; c0 < rows; c0 += 16) {
                const int n = std::min(16, rows - c0);
                draft_q4_gemm(m.dev, xq_ptr + (size_t) c0 * xstride, y + (size_t) c0 * n_out, n_in, n_out, n,
                              stream);
            }
        };
        bk::native_quantize_q8_1(taps_dev, xq, kTaps * kHidden, rows, stream);
        gemm_rows(fc, xq, ctx_fc, kTaps * kHidden, kHidden);
        bk::rms_norm_rows(ctx_fc, hidden_norm, ctx_norm, rows, kHidden, kEps, stream);
        bk::native_quantize_q8_1(ctx_norm, xq, kHidden, rows, stream);
        for (int t = 0; t < rows; ++t)
            pos_host[t * 3] = pos_host[t * 3 + 1] = pos_host[t * 3 + 2] = (int32_t) (pos0 + t);
        cuda_chk(cudaMemcpyAsync(pos3, pos_host, (size_t) rows * 3 * 4, cudaMemcpyHostToDevice, stream),
                 "draft pos copy");
        const int kvdim = kKvHeads * kHeadDim;
        for (int l = 0; l < kLayers; ++l) {
            Layer& L = layers[l];
            gemm_rows(L.k, xq, ctx_k, kHidden, kvdim);
            gemm_rows(L.v, xq, ctx_v, kHidden, kvdim);
            draft_attn_prep(nullptr, ctx_k, ctx_v, nullptr, L.k_norm, rows, 0, kKvHeads, pos3, pos0, L.ring_cap,
                            l != kLayers - 1, kTheta, kEps, nullptr, L.ring_k, L.ring_v, stream);
        }
        if (g_dt.on) { g_dt.commits++; g_dt.commit_rows += rows; g_dt.commit += dn_ms() - tc0; }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

int repeat_draft(const int32_t* text, size_t n, int max_drafts, int32_t* out) {
    const int32_t* end = text + n;
    const int32_t* next = nullptr;
    int same = kRepeatMatch - 1;
    for (const int32_t* at = end - 1; at > text && same < kMaxRepeat; --at) {   // `at`: the token after the earlier place
        int len = 0;
        while (at - len > text && len < kMaxRepeat && at[-1 - len] == end[-1 - len]) ++len;
        if (len > same) { same = len; next = at; }
    }
    if (!next) return 0;
    const int k = std::min(max_drafts, same - 1);
    for (int i = 0; i < k; ++i) out[i] = next + i < end ? next[i] : out[next + i - end];   // a short loop repeats its drafts
    return k;
}

bool DraftModel::draft_block(int32_t anchor, int64_t pos0, int& n_drafts, int32_t* out_ids, float* out_conf,
                             cudaStream_t stream, std::string& err) {
    const int n_draft = n_drafts;
    if (!active) { err = "draft model not loaded"; return false; }
    if (n_draft < 1 || n_draft > kMaxDrafts) { err = "draft_block: bad draft count"; return false; }
    try {
        const int kvdim = kKvHeads * kHeadDim;
        const int qdim = kHeads * kHeadDim;
        const double td0 = g_dt.on ? dn_ms() : 0.0;

        // Embeddings for [anchor, mask, ...].
        for (int r = 0; r < kBlock; ++r) {
            const int32_t tok = r == 0 ? anchor : kMaskToken;
            tok_host[r] = tok;
            block_pos_host[r * 3] = block_pos_host[r * 3 + 1] = block_pos_host[r * 3 + 2] = (int32_t) (pos0 + r);
            const uint16_t* erow = embed_bf16 + (size_t) tok * kHidden;
            float* dst = emb_host + (size_t) r * kHidden;
            for (int i = 0; i < kHidden; ++i) dst[i] = bf16_to_f32(erow[i]);
        }
        cuda_chk(cudaMemcpyAsync(tok_dev, tok_host, (size_t) kBlock * 4, cudaMemcpyHostToDevice, stream),
                 "draft tok copy");
        cuda_chk(cudaMemcpyAsync(pos3, block_pos_host, (size_t) kBlock * 3 * 4, cudaMemcpyHostToDevice, stream),
                 "draft pos copy");
        cuda_chk(cudaMemcpyAsync(x, emb_host, (size_t) kBlock * kHidden * 4, cudaMemcpyHostToDevice, stream),
                 "draft emb copy");

        double tmark = g_dt.on ? dn_ms() : 0.0;
        if (g_dt.on) g_dt.embed += tmark - td0;
        for (int l = 0; l < kLayers; ++l) {
            Layer& L = layers[l];
            bk::rms_norm_rows(x, L.in_norm, xn, kBlock, kHidden, kEps, stream);
            bk::native_quantize_q8_1(xn, xq, kHidden, kBlock, stream);
            draft_q4_gemm(L.conv_a.dev, xq, dyn, kHidden, kDyn, kBlock, stream);
            draft_conv(xn, dyn, L.base_a, conv_y, kBlock, kHidden, kConvGroup, kConvTaps, 0, kBlock, stream);

            bk::native_quantize_q8_1(conv_y, xq, kHidden, kBlock, stream);
            draft_q4_gemm(L.q.dev, xq, q, kHidden, qdim, kBlock, stream);
            draft_q4_gemm(L.k.dev, xq, k, kHidden, kvdim, kBlock, stream);
            draft_q4_gemm(L.v.dev, xq, v, kHidden, kvdim, kBlock, stream);

            draft_attn_prep(q, k, v, L.q_norm, L.k_norm, kBlock, kHeads, kKvHeads, pos3, pos0, L.ring_cap,
                            l != kLayers - 1, kTheta, kEps, qo, L.ring_k, L.ring_v, stream);

            const int span = (l == kLayers - 1) ? 16384 : 4096;
            bk::GqaWindowSeg seg;
            seg.k_cache = L.ring_k;
            seg.v_cache = L.ring_v;
            seg.pos0 = pos0;
            seg.T = kBlock;
            seg.hi = pos0 + kBlock;
            seg.window = span;
            seg.cap = L.ring_cap;
            seg.min_pos = ring_valid_from_;
            bk::gqa_window_attn_segs(qo, kHeads, kKvHeads, kHeadDim, &seg, 1, dattn_scratch,
                                     (int64_t) std::max(L.ring_cap, 1), attn, stream, true);

            bk::native_quantize_q8_1(attn, xq, qdim, kBlock, stream);
            draft_q4_gemm(L.o.dev, xq, tmp, qdim, kHidden, kBlock, stream);
            draft_conv_add(tmp, dyn, L.base_a, x, kBlock, kHidden, kConvGroup, kConvTaps, 1, kBlock, stream);

            bk::rms_norm_rows(x, L.post_norm, xn, kBlock, kHidden, kEps, stream);
            bk::native_quantize_q8_1(xn, xq, kHidden, kBlock, stream);
            draft_q4_gemm(L.conv_f.dev, xq, dyn, kHidden, kDyn, kBlock, stream);
            draft_conv(xn, dyn, L.base_f, conv_y, kBlock, kHidden, kConvGroup, kConvTaps, 0, kBlock, stream);

            bk::native_quantize_q8_1(conv_y, xq, kHidden, kBlock, stream);
            draft_q4_gemm(L.gate.dev, xq, gate, kHidden, kFfn, kBlock, stream);
            draft_q4_gemm(L.up.dev, xq, up, kHidden, kFfn, kBlock, stream);
            draft_swiglu(gate, up, h, (int64_t) kBlock * kFfn, stream);
            bk::native_quantize_q8_1(h, xq, kFfn, kBlock, stream);
            draft_q4_gemm(L.down.dev, xq, tmp, kFfn, kHidden, kBlock, stream);
            draft_conv_add(tmp, dyn, L.base_f, x, kBlock, kHidden, kConvGroup, kConvTaps, 1, kBlock, stream);
        }

        // Final norm over rows 1 .. n_draft.
        double tmark2 = g_dt.on ? dn_ms() : 0.0;
        if (g_dt.on) g_dt.layers += tmark2 - tmark;
        bk::rms_norm_rows(x + kHidden, norm_w, dnorm, n_draft, kHidden, kEps, stream);
        bk::native_quantize_q8_1(dnorm, xq, kHidden, n_draft, stream);
        bk::native_mmvq(head_type, head_w, xq, dlogits, kHidden, kDraftVocab, n_draft, stream);
        draft_q4_gemm(hidden_proj.dev, xq, dsel, kHidden, kRank, n_draft, stream);
        double tmark3 = g_dt.on ? dn_ms() : 0.0;
        if (g_dt.on) g_dt.head += tmark3 - tmark2;
        bk::row_logprobs(dlogits, n_draft, kDraftVocab, tok_dev + 1, kTopK, dlp, dlp_scratch, stream);
        double tmark4 = g_dt.on ? dn_ms() : 0.0;
        if (g_dt.on) g_dt.logprobs += tmark4 - tmark3;
        bk::candidate_path(dlp, bk::kLogprobStride, kTopK, dsel, pred_cb, succ_cb, kRank, tok_dev, n_draft, ids_dev,
                           conf_dev, bk::CandidateDraw{}, stream, nullptr, nullptr, nullptr);
        if (g_dt.on) g_dt.path += dn_ms() - tmark4;

        cuda_chk(cudaMemcpyAsync(ids_host, ids_dev, (size_t) n_draft * 4, cudaMemcpyDeviceToHost, stream),
                 "draft ids D2H");
        cuda_chk(cudaMemcpyAsync(conf_host, conf_dev, (size_t) n_draft * 4, cudaMemcpyDeviceToHost, stream),
                 "draft conf D2H");
        const double tds0 = g_dt.on ? dn_ms() : 0.0;
        draft_sync_spin(stream);
        if (g_dt.on) {
            const double tde = dn_ms();
            g_dt.sync += tde - tds0;
            g_dt.calls++;
            (void) td0;
        }
        for (int i = 0; i < n_draft; ++i) {
            out_ids[i] = ids_host[i];
            if (out_conf) out_conf[i] = conf_host[i];
        }
        // A draft costs the target model one more row; keep those likely enough to be accepted.
        float reach = 1;
        n_drafts = 0;
        while (n_drafts < n_draft && (reach *= conf_host[n_drafts]) >= min_reach) ++n_drafts;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

}  // namespace nemo
