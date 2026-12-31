#include "model.hpp"

#include "cuda_util.hpp"
#include "nemo_ops.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <fcntl.h>
#include <unistd.h>
#include <atomic>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <sys/mman.h>

namespace nemo {

namespace m5 = basalt::models::mistral5;
namespace bk = basalt::kernels;

struct PhaseTiming {
    double router = 0, swaps = 0, cpu_prep = 0, gpu_launch = 0, cpu_pool = 0, result_merge = 0;
    double final_sync = 0, verify_head = 0, settle_commit = 0, settle_taps = 0, total = 0;
    double cache_lookup = 0, copy_latent = 0, quant_act = 0, job_build = 0;
    int64_t calls = 0, rows = 0, cpu_jobs = 0, gpu_jobs = 0, late_jobs = 0, swaps_n = 0;
    bool on = false;
};
static PhaseTiming g_pt;
static bool g_pt_init = []() {
    g_pt.on = std::getenv("NEMO_TIMING") != nullptr;
    return true;
}();
static void print_phase_timing() {
    if (!g_pt.on || !g_pt.calls) return;
    std::fprintf(stderr,
                 "TIMING calls=%lld rows=%lld total=%.1fms | router=%.1f swaps=%.1f(n=%lld) cpu_prep=%.1f "
                 "gpu_launch=%.1f cpu_pool=%.1f result=%.1f final_sync=%.1f verify_head=%.1f "
                 "settle_commit=%.1f settle_taps=%.1f cache=%.1f copy_lat=%.1f qact=%.1f jobs=%.1f | "
                 "cpu_jobs=%lld gpu_jobs=%lld late_jobs=%lld\n",
                 (long long) g_pt.calls, (long long) g_pt.rows, g_pt.total, g_pt.router, g_pt.swaps,
                 (long long) g_pt.swaps_n, g_pt.cpu_prep, g_pt.gpu_launch, g_pt.cpu_pool, g_pt.result_merge,
                 g_pt.final_sync, g_pt.verify_head, g_pt.settle_commit, g_pt.settle_taps,
                 g_pt.cache_lookup, g_pt.copy_latent, g_pt.quant_act, g_pt.job_build,
                 (long long) g_pt.cpu_jobs, (long long) g_pt.gpu_jobs, (long long) g_pt.late_jobs);
}

namespace {

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

float bf16_to_float(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

size_t align_up(size_t x, size_t a) { return (x + a - 1) / a * a; }

size_t available_host_bytes() {
    std::ifstream f("/proc/meminfo");
    std::string key, unit;
    size_t kb = 0;
    while (f >> key >> kb >> unit) {
        if (key == "MemAvailable:") return kb * 1024ull;
        std::string rest;
        std::getline(f, rest);
    }
    return 0;
}

}  // namespace

Model::~Model() { destroy(); }

void Model::destroy() {
    print_phase_timing();
    for (cudaStream_t cs : {copy_stream, expert_stream, evict_stream}) if (cs) (void) cudaStreamSynchronize(cs);
    if (router_done) { cudaEventDestroy(router_done); router_done = nullptr; }
    destroy_stream();
    drafter.destroy();
    if (verify_argmax_host) { cudaFreeHost(verify_argmax_host); verify_argmax_host = nullptr; }
    if (argmax_host) { cudaFreeHost(argmax_host); argmax_host = nullptr; }
    for (void* p : dev_allocs) cudaFree(p);
    dev_allocs.clear();
    if (dense_arena) cudaFree(dense_arena);
    dense_arena = nullptr;
    for (auto& L : layers) {
        if (L.blob_table_pinned) { cudaFreeHost(L.blob_table_pinned); L.blob_table_pinned = nullptr; }
    }
    if (host_experts) {
        if (host_experts_registered) cudaHostUnregister(host_experts);
        std::free(host_experts);
    }
    host_experts = nullptr;
    host_experts_registered = false;
    if (pool) delete pool;
    pool = nullptr;
    if (emb_host) { cudaFreeHost(emb_host); emb_host = nullptr; }
    if (router_logits_host) { cudaFreeHost(router_logits_host); router_logits_host = nullptr; }
    if (latent_host) { cudaFreeHost(latent_host); latent_host = nullptr; }
    if (expert_out_host) { cudaFreeHost(expert_out_host); expert_out_host = nullptr; }
    if (logits_host) { cudaFreeHost(logits_host); logits_host = nullptr; }
    if (ids_host) { cudaFreeHost(ids_host); ids_host = nullptr; }
    if (pos_host) { cudaFreeHost(pos_host); pos_host = nullptr; }
    if (act_host) { cudaFreeHost(act_host); act_host = nullptr; }
    if (host_map_host) { cudaFreeHost(host_map_host); host_map_host = nullptr; }
    if (swap_ev) { cudaEventDestroy(swap_ev); swap_ev = nullptr; }
    for (auto& L : layers)
        if (L.left) { cudaEventDestroy(L.left); L.left = nullptr; }
    for (cudaStream_t* cs : {&copy_stream, &expert_stream, &evict_stream}) if (*cs) { cudaStreamDestroy(*cs); *cs = nullptr; }
    if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
}

void* Model::alloc_dev(size_t bytes) {
    if (bytes == 0) bytes = 16;
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    CUDA_CHECK(cudaMemset(p, 0, bytes));
    dev_allocs.push_back(p);
    return p;
}

bool Model::load(const std::string& path, const Config& c, std::string& err) {
    cfg = c;
    try {
        std::string gerr;
        if (!gg.open(path, gerr)) { err = gerr; return false; }
        const auto& m = gg.meta;
        if (!m.vocab_json.empty() && m.n_vocab == 0) { err = "missing vocab"; return false; }
        if (m.n_layers != 40 || m.n_embd != 3072 || m.n_experts != 512 || m.n_used != 10 ||
            m.latent != 768 || m.idx_heads != 4 || m.idx_dim != 128 || m.idx_topk != 2048 ||
            m.ssm_groups != 24 || m.ssm_state != 128 || m.ssm_inner != 1536 || m.ssm_conv != 4) {
            err = "unsupported NemoChonk configuration";
            return false;
        }
        cfg.m = m;
        if (cfg.prompt_chunk < 1 || cfg.prompt_chunk > kMaxPromptRows) {
            err = "--prompt-chunk must be 1.." + std::to_string(kMaxPromptRows);
            return false;
        }
        max_rows = cfg.prompt_chunk;
        max_pairs = max_rows * 10;
        context = cfg.context > 0 ? cfg.context : 8192;
        cfg.context = context;

        if (cfg.ram_budget == 0) {
            size_t avail = available_host_bytes();
            size_t margin = 1024ull << 20;
            // No fixed cap: use all available host RAM minus a 1 GiB margin so the
            // routed-expert host pool fits even with larger contexts and the drafter.
            cfg.ram_budget = avail > margin ? avail - margin : avail * 8 / 10;
        }

        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&swap_ev, cudaEventDisableTiming));
        for (cudaStream_t* cs : {&copy_stream, &expert_stream, &evict_stream})
            CUDA_CHECK(cudaStreamCreateWithFlags(cs, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&router_done, cudaEventDisableTiming));

        // Pinned host buffers.
        auto halloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            CUDA_CHECK(cudaHostAlloc(&p, bytes, cudaHostAllocDefault));
            return p;
        };
        emb_host = (float*) halloc((size_t) max_rows * m.n_embd * 4);
        router_logits_host = (float*) halloc((size_t) max_rows * m.n_experts * 4);
        latent_host = (float*) halloc((size_t) max_rows * m.latent * 4);
        expert_out_host = (float*) halloc((size_t) max_pairs * m.latent * 4);
        logits_host = (float*) halloc((size_t) m.n_vocab * 4);
        ids_host = (int32_t*) halloc((size_t) max_pairs * 4);
        pos_host = (int32_t*) halloc((size_t) max_rows * 4);
        act_host = (uint8_t*) halloc((size_t) max_rows * 8192);
        if (max_pairs > 128) host_map_host = (int32_t*) halloc((size_t) max_pairs * 4);

        std::fprintf(stderr, "nemo: loading dense weights...\n"); std::fflush(stderr);
        if (!load_dense()) return false;
        std::fprintf(stderr, "nemo: dense loaded (%.1f MiB)\n", (double) dense_bytes / (1 << 20)); std::fflush(stderr);
        if (!cfg.draft_dir.empty()) {
            if (!drafter.load(cfg.draft_dir, (const uint16_t*) embed_data, head.dev, head.type, (int) context, max_rows,
                              stream, err))
                return false;
        }
        if (!setup_scratch(err)) return false;
        setup_stream();
        std::fprintf(stderr, "nemo: scratch ready\n"); std::fflush(stderr);
        if (!setup_experts(path, err)) return false;
        std::fprintf(stderr, "nemo: experts ready\n"); std::fflush(stderr);

        const int hc = (int) std::thread::hardware_concurrency();
        pool_workers = hc > 2 ? hc - 2 : std::max(1, hc);
        if (const char* e = std::getenv("NEMO_POOL_WORKERS")) pool_workers = std::max(1, std::atoi(e));
        if (const char* e = std::getenv("NEMO_CACHE_SWAPS")) cache_max_swaps = std::atoi(e);
        if (const char* e = std::getenv("NEMO_STREAM_SWAPS")) stream_max_swaps = std::atoi(e);
        if (const char* e = std::getenv("NEMO_DRAFT_REACH")) drafter.min_reach = (float) std::atof(e);
        if (const char* e = std::getenv("NEMO_HEAT_HALF_LIFE")) heat_half_life = std::max(1.0, std::atof(e));
        if (const char* e = std::getenv("NEMO_PCIE_SHARE")) pcie_share = std::clamp((float) std::atof(e), 0.f, 1.f);
        pool = new basalt::kernels::cpu::ExpertPool(pool_workers);
        std::fprintf(stderr, "nemo: cpu pool ready (%d workers)\n", pool->workers()); std::fflush(stderr);
        if (!reset_state(err)) return false;
        print_plan();
        std::fflush(stdout);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool Model::load_dense() {
    const auto& m = gg.meta;
    const int E = m.n_embd;
    struct Item {
        const TensorInfo* t = nullptr;
        size_t off = 0;
        int kind = 0;  // 0 raw, 1 bf16->f32, 2 ssm_a->a_log, 3 hc_mix diag
    };
    std::vector<Item> items;
    std::vector<size_t> off(gg.tensors.size(), SIZE_MAX);
    size_t cursor = 0;
    auto layer_of = [](const std::string& name) -> int {
        if (name.rfind("blk.", 0) != 0) return -1;
        size_t e = 4;
        while (e < name.size() && name[e] >= '0' && name[e] <= '9') ++e;
        return e > 4 ? std::stoi(name.substr(4, e - 4)) : -1;
    };
    auto is_gdp_layer = [&](int l) {
        return l >= 0 && l < (int) m.head_kv.size() && m.head_kv[(size_t) l] == 0;
    };
    for (const auto& t : gg.tensors) {
        if (t.name == "token_embd.weight" || ends_with(t.name, "ffn_up_exps.weight") ||
            ends_with(t.name, "ffn_down_exps.weight"))
            continue;
        int kind = 0;
        size_t bytes = (size_t) t.bytes;
        const int l = layer_of(t.name);
        if (ends_with(t.name, ".ssm_alpha.weight")) {
            kind = 1;
            uint64_t elems = 1;
            for (uint64_t d : t.dims) elems *= d;
            bytes = (size_t) elems * 4;
        } else if (ends_with(t.name, ".ssm_beta.weight")) {
            kind = 7;
            uint64_t elems = 1;
            for (uint64_t d : t.dims) elems *= d;
            bytes = (size_t) elems * 4;
        } else if (ends_with(t.name, ".attn_k.weight") && is_gdp_layer(l)) {
            kind = 4;
        } else if (ends_with(t.name, ".attn_v.weight") && is_gdp_layer(l)) {
            kind = 5;
        } else if (ends_with(t.name, ".ssm_conv1d.weight") && is_gdp_layer(l)) {
            kind = 6;
        } else if (ends_with(t.name, ".ssm_a.weight")) {
            kind = 2;
            bytes = (size_t) t.dims.at(0) * 4;
        } else if (ends_with(t.name, "_mix.weight")) {
            kind = 3;
            bytes = 12;
        }
        cursor = align_up(cursor, 256);
        size_t o = cursor;
        off[&t - gg.tensors.data()] = o;
        cursor += bytes;
        items.push_back({&t, o, kind});
    }
    dense_bytes = cursor;
    CUDA_CHECK(cudaMalloc(&dense_arena, dense_bytes));

    for (const auto& it : items) {
        uint8_t* dst = (uint8_t*) dense_arena + it.off;
        const auto* t = it.t;
        if (it.kind == 0) {
            CUDA_CHECK(cudaMemcpy(dst, t->data, (size_t) t->bytes, cudaMemcpyHostToDevice));
        } else if (it.kind == 1) {
            uint64_t elems = 1;
            for (uint64_t d : t->dims) elems *= d;
            std::vector<float> tmp((size_t) elems);
            const uint16_t* src = (const uint16_t*) t->data;
            for (uint64_t i = 0; i < elems; ++i) tmp[(size_t) i] = bf16_to_float(src[i]);
            CUDA_CHECK(cudaMemcpy(dst, tmp.data(), (size_t) elems * 4, cudaMemcpyHostToDevice));
        } else if (it.kind == 2) {
            const float* src = (const float*) t->data;
            uint64_t n = t->dims.at(0);
            std::vector<float> tmp((size_t) n);
            for (uint64_t i = 0; i < n; ++i) tmp[(size_t) i] = std::log(-src[i]);
            CUDA_CHECK(cudaMemcpy(dst, tmp.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        } else if (it.kind == 4 || it.kind == 5) {
            // GGUF stores the GDP key/value projection rows as [step][head][dim]; the
            // DeltaProduct kernels read them as [head][step][dim]. Permute whole rows.
            const int d = it.kind == 4 ? 128 : 64;
            const int heads = 24, steps = 3;
            const size_t row_bytes = ggml_row_bytes(t->type, 3072);
            std::vector<uint8_t> tmp((size_t) t->bytes);
            for (int s = 0; s < steps; ++s)
                for (int h = 0; h < heads; ++h) {
                    const int src_row = s * heads * d + h * d;
                    const int dst_row = h * steps * d + s * d;
                    std::memcpy(tmp.data() + (size_t) dst_row * row_bytes,
                                t->data + (size_t) src_row * row_bytes, (size_t) d * row_bytes);
                }
            CUDA_CHECK(cudaMemcpy(dst, tmp.data(), (size_t) t->bytes, cudaMemcpyHostToDevice));
        } else if (it.kind == 6) {
            // ssm_conv1d is [4][channels]; GGUF lays the k/v channels out as [step][head][dim].
            const float* src = (const float*) t->data;
            std::vector<float> tmp((size_t) t->bytes / 4);
            auto copy_ch = [&](int sc, int dc) {
                std::memcpy(tmp.data() + (size_t) dc * 4, src + (size_t) sc * 4, 4 * sizeof(float));
            };
            for (int c = 0; c < 3072; ++c) copy_ch(c, c);
            for (int s = 0; s < 3; ++s)
                for (int h = 0; h < 24; ++h)
                    for (int i = 0; i < 128; ++i) {
                        int sc = 3072 + s * (24 * 128) + h * 128 + i;
                        int dc = 3072 + h * (3 * 128) + s * 128 + i;
                        copy_ch(sc, dc);
                    }
            for (int s = 0; s < 3; ++s)
                for (int h = 0; h < 24; ++h)
                    for (int i = 0; i < 64; ++i) {
                        int sc = 12288 + s * (24 * 64) + h * 64 + i;
                        int dc = 12288 + h * (3 * 64) + s * 64 + i;
                        copy_ch(sc, dc);
                    }
            CUDA_CHECK(cudaMemcpy(dst, tmp.data(), (size_t) t->bytes, cudaMemcpyHostToDevice));
        } else if (it.kind == 7) {
            // ssm_beta rows are [step][head] in GGUF; the kernels read [head][step].
            const uint16_t* src = (const uint16_t*) t->data;
            std::vector<float> tmp((size_t) 72 * 3072);
            for (int s = 0; s < 3; ++s)
                for (int h = 0; h < 24; ++h) {
                    const int sr = s * 24 + h, dr = h * 3 + s;
                    for (int i = 0; i < 3072; ++i)
                        tmp[(size_t) dr * 3072 + i] = bf16_to_float(src[(size_t) sr * 3072 + i]);
                }
            CUDA_CHECK(cudaMemcpy(dst, tmp.data(), tmp.size() * 4, cudaMemcpyHostToDevice));
        } else {
            const float* src = (const float*) t->data;
            float d[3] = {src[0], src[4], src[8]};
            CUDA_CHECK(cudaMemcpy(dst, d, sizeof(d), cudaMemcpyHostToDevice));
        }
    }

    auto find_t = [&](const std::string& name) -> const TensorInfo* {
        const TensorInfo* t = gg.find(name);
        if (!t) throw std::runtime_error("missing tensor " + name);
        return t;
    };
    auto require_dims = [&](const std::string& name, std::initializer_list<uint64_t> dims) -> const TensorInfo* {
        const TensorInfo* t = find_t(name);
        if (t->dims.size() != dims.size()) throw std::runtime_error("bad rank for " + name);
        size_t i = 0;
        for (uint64_t d : dims) {
            if (t->dims[i++] != d) throw std::runtime_error("bad shape for " + name);
        }
        return t;
    };
    auto dptr = [&](const std::string& name) -> const void* {
        auto it = gg.index.find(name);
        if (it == gg.index.end()) throw std::runtime_error("missing tensor " + name);
        size_t o = off[it->second];
        if (o == SIZE_MAX) throw std::runtime_error("tensor not staged: " + name);
        return (const uint8_t*) dense_arena + o;
    };
    auto vec = [&](const std::string& name, int n) -> const float* {
        const TensorInfo* t = require_dims(name, {(uint64_t) n});
        if (t->type != GGML_TYPE_F32) throw std::runtime_error("expected F32 vector " + name);
        return (const float*) dptr(name);
    };
    auto mat = [&](const std::string& name, int nin, int nout) -> Mat {
        const TensorInfo* t = require_dims(name, {(uint64_t) nin, (uint64_t) nout});
        if (!bk::native_mmvq_supported((int) t->type))
            throw std::runtime_error("unsupported quant type for " + name);
        return Mat{dptr(name), (int) t->type, nin, nout};
    };
    auto f32mat = [&](const std::string& name, int nin, int nout) -> F32Mat {
        const TensorInfo* t = require_dims(name, {(uint64_t) nin, (uint64_t) nout});
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_BF16)
            throw std::runtime_error("expected matrix " + name);
        return F32Mat{(const float*) dptr(name), nin, nout};
    };

    // Global tensors.
    const TensorInfo* emb = require_dims("token_embd.weight", {(uint64_t) E, (uint64_t) m.n_vocab});
    if (emb->type != GGML_TYPE_BF16) throw std::runtime_error("token_embd is not BF16");
    embed_data = emb->data;
    output_norm = vec("output_norm.weight", E);
    hc_head_read = vec("hc_head_read.weight", 3);
    const TensorInfo* out = require_dims("output.weight", {(uint64_t) E, (uint64_t) m.n_vocab});
    if (!bk::native_mmvq_supported((int) out->type)) throw std::runtime_error("unsupported output type");
    head = Mat{dptr("output.weight"), (int) out->type, E, m.n_vocab};

    layers.clear();
    layers.resize(m.n_layers);
    n_gdp = n_attn = n_moe = 0;
    for (int i = 0; i < m.n_layers; ++i) {
        Layer& L = layers[(size_t) i];
        L.index = i;
        const std::string p = "blk." + std::to_string(i) + ".";
        L.is_attn = i < (int) m.head_kv.size() && m.head_kv[(size_t) i] != 0;
        L.is_moe = i < (int) m.expert_ff_len.size() && m.expert_ff_len[(size_t) i] > 0;

        L.attn_norm = vec(p + "attn_norm.weight", E);
        L.hc_attn_read = vec(p + "hc_attn_read.weight", 3);
        L.hc_attn_write = vec(p + "hc_attn_write.weight", 3);
        require_dims(p + "hc_attn_mix.weight", {3, 3});
        L.hc_attn_mix_diag = (const float*) dptr(p + "hc_attn_mix.weight");
        const bool has_ffn = (L.is_moe ||
            (i < (int) m.ffn_len.size() && m.ffn_len[(size_t) i] > 0));
        if (has_ffn) {
            L.ffn_norm = vec(p + "ffn_norm.weight", E);
            L.hc_ffn_read = vec(p + "hc_ffn_read.weight", 3);
            L.hc_ffn_write = vec(p + "hc_ffn_write.weight", 3);
            require_dims(p + "hc_ffn_mix.weight", {3, 3});
            L.hc_ffn_mix_diag = (const float*) dptr(p + "hc_ffn_mix.weight");
        }

        if (L.is_attn) {
            L.attn_idx = n_attn++;
            L.attn_q = mat(p + "attn_q.weight", E, 4096);
            L.attn_k = mat(p + "attn_k.weight", E, 256);
            L.attn_v = mat(p + "attn_v.weight", E, 256);
            L.attn_o = mat(p + "attn_output.weight", 4096, E);
            L.idx_k = mat(p + "indexer.attn_k.weight", E, 128);
            L.idx_qb = mat(p + "indexer.attn_q_b.weight", E, 512);
            L.idx_proj = f32mat(p + "indexer.proj.weight", E, 4);
            L.idx_q_norm = vec(p + "indexer.q_norm.weight", E);
            L.idx_q_bias = vec(p + "indexer.q_norm.bias", E);
            L.idx_k_norm = vec(p + "indexer.k_norm.weight", 128);
            L.idx_k_bias = vec(p + "indexer.k_norm.bias", 128);
        } else {
            L.gdp_idx = n_gdp++;
            L.wq = mat(p + "attn_q.weight", E, 3072);
            L.wk = mat(p + "attn_k.weight", E, 9216);
            L.wv = mat(p + "attn_v.weight", E, 4608);
            L.wgate = mat(p + "attn_gate.weight", E, 1536);
            L.wo = mat(p + "attn_output.weight", 1536, E);
            L.ssm_alpha = f32mat(p + "ssm_alpha.weight", E, 24);
            L.ssm_beta = f32mat(p + "ssm_beta.weight", E, 72);
            const TensorInfo* conv = require_dims(p + "ssm_conv1d.weight", {4, 16896});
            if (conv->type != GGML_TYPE_F32) throw std::runtime_error("ssm_conv1d not F32");
            L.ssm_conv = (const float*) dptr(p + "ssm_conv1d.weight");
            L.ssm_a_log = (const float*) dptr(p + "ssm_a.weight");
            L.ssm_dt_bias = vec(p + "ssm_dt.bias", 24);
            L.ssm_norm = vec(p + "ssm_norm.weight", 1536);
        }

        if (L.is_moe) {
            L.moe_idx = n_moe++;
            L.hc_moe_read = vec(p + "hc_moe_read.weight", 3);
            L.ffn_pre_exp_norm = vec(p + "ffn_pre_exp_norm.weight", E);
            L.router = f32mat(p + "ffn_gate_inp.weight", E, m.n_experts);
            L.router_bias = vec(p + "exp_probs_b.bias", m.n_experts);
            {
                const TensorInfo* bt = find_t(p + "exp_probs_b.bias");
                const float* bh = (const float*) bt->data;
                L.router_bias_host.assign(bh, bh + m.n_experts);
            }
            L.latent_down = mat(p + "ffn_latent_down.weight", E, m.latent);
            L.latent_up = mat(p + "ffn_latent_up.weight", m.latent, E);
            L.routed_norm = vec(p + "ffn_routed_norm.weight", m.latent);
            L.shexp_up = mat(p + "ffn_up_shexp.weight", E, 4096);
            L.shexp_down = mat(p + "ffn_down_shexp.weight", 4096, E);

            const TensorInfo* up_t = require_dims(p + "ffn_up_exps.weight", {(uint64_t) m.latent, 4096, (uint64_t) m.n_experts});
            const TensorInfo* dn_t = require_dims(p + "ffn_down_exps.weight", {4096, (uint64_t) m.latent, (uint64_t) m.n_experts});
            L.up_type = (int) up_t->type;
            L.down_type = (int) dn_t->type;
            L.up_size = 4096ull * ggml_row_bytes((uint32_t) L.up_type, m.latent);
            L.down_size = (uint64_t) m.latent * ggml_row_bytes((uint32_t) L.down_type, 4096);
            L.blob_size = L.up_size + L.down_size;
            if (up_t->bytes != L.up_size * m.n_experts || dn_t->bytes != L.down_size * m.n_experts)
                throw std::runtime_error("expert tensor size mismatch in layer " + std::to_string(i));
            L.vram_stride = align_up((size_t) L.blob_size, 256);
            L.host_stride = align_up((size_t) L.blob_size, 64);
            std::string ferr;
            if (!bk::cpu::native_fmt(L.up_type, L.down_type, m.latent, 4096, L.cpu_fmt, ferr))
                throw std::runtime_error("CPU expert format layer " + std::to_string(i) + ": " + ferr);
            bk::cpu::native_fmt_gateless(L.cpu_fmt, 16.f);
            L.cpu_fmt_ok = true;
            if (L.cpu_fmt.bytes != L.blob_size)
                throw std::runtime_error("CPU expert blob size mismatch layer " + std::to_string(i));
            L.gpu_layout = bk::native_expert_layout(L.up_type, L.down_type, m.latent, 4096);
            bk::native_expert_gateless(L.gpu_layout, 16.f);
            L.gpu_grouped_ok = bk::native_expert_supported(L.up_type, L.down_type, m.latent, 4096) &&
                               L.gpu_layout.bytes == L.blob_size;
        } else if (has_ffn) {
            L.ffn_up = mat(p + "ffn_up.weight", E, 12288);
            L.ffn_down = mat(p + "ffn_down.weight", 12288, E);
        }
    }
    return true;
}

bool Model::setup_scratch(std::string& err) {
    try {
        if (!std::getenv("NEMO_NO_MMA")) bk::iq_set_mmvq_mma(true);
        if (!std::getenv("NEMO_NO_NATIVE_MMA")) {
            int mt = 3;
            if (const char* e = std::getenv("NEMO_NATIVE_MMA_MIN")) mt = std::atoi(e);
            bk::native_mmvq_set_mma_columns(true, mt);
        }
        const auto& m = gg.meta;
        const int E = m.n_embd;
        const int topk = m.idx_topk;
        const int64_t ctx = context;
        const size_t kv_row = m5::kv_row_bytes(m5::KvFmt::Bf16);
        gdp_state = (float*) alloc_dev((size_t) n_gdp * 24 * 64 * 128 * 4);
        gdp_conv = (float*) alloc_dev((size_t) n_gdp * 3 * 16896 * 4);
        kv_pos_bytes = (size_t) n_attn * kv_row;
        kv_cache = (uint8_t*) alloc_dev((size_t) ctx * kv_pos_bytes);
        kv_rows = std::min<int64_t>(ctx, kKvStep);
        idx_cache = (uint8_t*) alloc_dev((size_t) n_attn * (size_t) ctx * m5::kIdxRowBytes);

        const size_t R = (size_t) max_rows;
        const size_t P = (size_t) max_pairs;
        streams = (float*) alloc_dev(R * 3 * E * 4);
        emb_dev = (float*) alloc_dev(R * E * 4);
        xa = (float*) alloc_dev(R * E * 4);
        xr = (float*) alloc_dev(R * E * 4);
        xf = (float*) alloc_dev(R * E * 4);
        upd = (float*) alloc_dev(R * E * 4);
        shared_out = (float*) alloc_dev(R * E * 4);
        latent_up_out = (float*) alloc_dev(R * E * 4);
        hidden_out = (float*) alloc_dev(R * E * 4);
        proj = (float*) alloc_dev(R * 18432 * 4);
        gdp_parts = (float*) alloc_dev(R * 18432 * 4);
        gdp_conv_out = (float*) alloc_dev(R * 16896 * 4);
        gdp_in_copy = (float*) alloc_dev(R * 16896 * 4);
        gdp_ab = (float*) alloc_dev(R * 96 * 4);
        gdp_go = (float*) alloc_dev(R * 1536 * 4);
        gdp_gn = (float*) alloc_dev(R * 1536 * 4);
        q = (float*) alloc_dev(R * 4096 * 4);
        k = (float*) alloc_dev(R * 256 * 4);
        v = (float*) alloc_dev(R * 256 * 4);
        attn_out = (float*) alloc_dev(R * 4096 * 4);
        idx_kw = (float*) alloc_dev(R * 144 * 4);
        idx_kw_raw = (float*) alloc_dev(R * 128 * 4);
        idx_q = (float*) alloc_dev(R * 512 * 4);
        idx_xln = (float*) alloc_dev(R * E * 4);
        idx_qf = (float*) alloc_dev(R * 512 * 4);
        idx_qw = (float*) alloc_dev(R * 4 * 4);
        idx_scores = (float*) alloc_dev(R * (size_t) ctx * 4);
        idx_sel = (int32_t*) alloc_dev(R * (size_t) topk * 4);
        attn_scratch = alloc_dev(m5::attn_scratch_bytes(kSplitAttnRows, 16, topk, ctx));
        size_t top_scr = m5::idx_topk_scratch_bytes(max_rows, topk, ctx);
        idx_scratch = alloc_dev(top_scr);
        router_logits = (float*) alloc_dev(R * m.n_experts * 4);
        latent = (float*) alloc_dev(R * m.latent * 4);
        latent_norm = (float*) alloc_dev(R * m.latent * 4);
        expert_out = (float*) alloc_dev(P * m.latent * 4);
        host_expert_out = (float*) alloc_dev(P * m.latent * 4);
        ff_h = (float*) alloc_dev(R * 12288 * 4);
        logits = (float*) alloc_dev((size_t) m.n_vocab * 4);
        argmax_vals = (float*) alloc_dev((size_t) kMaxRows * kRowArgmaxParts * 4);
        argmax_idx = (int32_t*) alloc_dev((size_t) kMaxRows * kRowArgmaxParts * 4);
        argmax_dev = (int32_t*) alloc_dev((size_t) kMaxRows * 4);
        if (cudaHostAlloc((void**) &argmax_host, (size_t) kMaxRows * 4, cudaHostAllocDefault) != cudaSuccess)
            throw std::runtime_error("failed to allocate argmax host buffer");
        if (drafter.active) {
            verify_logits = (float*) alloc_dev((size_t) kMaxRows * m.n_vocab * 4);
            verify_argmax_dev = (int32_t*) alloc_dev((size_t) kMaxRows * 4);
            if (cudaHostAlloc((void**) &verify_argmax_host, (size_t) kMaxRows * 4, cudaHostAllocDefault) != cudaSuccess)
                throw std::runtime_error("failed to allocate verify argmax host buffer");
            gdp_win_state = (float*) alloc_dev((size_t) n_gdp * 24 * 64 * 128 * 4);
            gdp_rec_conv = (float*) alloc_dev((size_t) n_gdp * 16 * 16896 * 4);
            gdp_rec_in = (float*) alloc_dev((size_t) n_gdp * 16 * 16896 * 4);
            gdp_rec_ab = (float*) alloc_dev((size_t) n_gdp * 16 * 96 * 4);
        }
        xq_bytes = bk::native_q8_1_bytes(12288, max_rows);
        xq = (uint8_t*) alloc_dev(xq_bytes);
        xq_shexp = (uint8_t*) alloc_dev(bk::native_q8_1_bytes(12288, max_rows));
        const int group_cap = std::max(128, std::min(max_pairs, (int) m.n_experts) + 2);
        const int pair_cap = std::max(128, max_pairs);
        ex_ptr = (uint64_t*) alloc_dev((size_t) group_cap * 8);
        ex_start = (int32_t*) alloc_dev((size_t) group_cap * 4);
        ex_n = (int32_t*) alloc_dev(4);
        ex_dst = (int32_t*) alloc_dev((size_t) pair_cap * 4);
        ex_tok = (int32_t*) alloc_dev((size_t) pair_cap * 4);
        if (max_pairs > 128) host_map_dev = (int32_t*) alloc_dev((size_t) max_pairs * 4);
        size_t max_ex = 1024;
        for (const auto& L : layers)
            if (L.is_moe && L.gpu_grouped_ok)
                max_ex = std::max(max_ex, bk::native_expert_scratch_bytes(L.gpu_layout, max_pairs));
        ex_scratch_bytes = max_ex;
        ex_scratch = alloc_dev(max_ex);
        {
            size_t dummy = 0;
            for (const auto& L : layers) if (L.is_moe) dummy = std::max(dummy, (size_t) L.blob_size);
            if (dummy) (void) alloc_dev(dummy);   // matches the historical scratch allocation
        }
        pos_dev = (int32_t*) alloc_dev(R * 4);
        ids_dev = (int32_t*) alloc_dev(P * 4);
        weights_dev = (float*) alloc_dev(P * 4);
        scratch_bytes = 0;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool Model::setup_experts(const std::string& path, std::string& err) {
    try {
        const auto& m = gg.meta;
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        size_t reserve = 256ull << 20;
        size_t budget = free_b > reserve ? free_b - reserve : 0;
        if (cfg.vram_budget > 0) budget = std::min(budget, cfg.vram_budget);

        std::vector<int> nv(layers.size(), 0);
        size_t used = 0;
        for (;;) {
            int best = -1;
            int best_n = 1 << 30;
            for (size_t i = 0; i < layers.size(); ++i) {
                const Layer& L = layers[i];
                if (!L.is_moe || nv[i] >= m.n_experts) continue;
                if (used + L.vram_stride > budget) continue;
                if (nv[i] < best_n) { best_n = nv[i]; best = (int) i; }
            }
            if (best < 0) break;
            used += layers[(size_t) best].vram_stride;
            nv[(size_t) best]++;
        }
        size_t host_bytes = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            Layer& L = layers[i];
            if (!L.is_moe) continue;
            L.n_vram = nv[i];
            host_bytes += (size_t) (m.n_experts - nv[i]) * L.host_stride;
        }
        size_t vram_spare = 0;
        for (size_t i = 0; i < layers.size(); ++i)
            if (layers[i].is_moe) vram_spare += layers[i].vram_stride;
        vram_expert_bytes = used + vram_spare;
        host_expert_bytes = host_bytes;
        if (host_bytes > cfg.ram_budget) {
            err = "not enough RAM for host experts: need " + std::to_string(host_bytes >> 20) +
                  " MiB, budget " + std::to_string(cfg.ram_budget >> 20) + " MiB";
            return false;
        }
        if (vram_expert_bytes) CUDA_CHECK(cudaMalloc(&vram_expert_arena, vram_expert_bytes));
        if (host_expert_bytes) {
            void* p = nullptr;
            if (posix_memalign(&p, 64, host_expert_bytes) != 0 || !p) {
                err = "failed to allocate host expert buffer of " + std::to_string(host_expert_bytes >> 20) + " MiB";
                return false;
            }
            host_experts = (uint8_t*) p;
            (void) madvise(host_experts, host_expert_bytes, MADV_HUGEPAGE);
            if (mlock(host_experts, host_expert_bytes) != 0)
                std::fprintf(stderr, "nemo: warning: mlock of host experts failed\n");
            else
                std::fprintf(stderr, "nemo: host experts locked in RAM\n");
            if (cudaHostRegister(host_experts, host_expert_bytes, cudaHostRegisterDefault) == cudaSuccess) {
                host_experts_registered = true;
            } else {
                (void) cudaGetLastError();
                std::fprintf(stderr, "nemo: warning: cudaHostRegister failed (expert copies will be slower)\n");
                stream_rows = 0;
            }
            std::fflush(stderr);
        }

        struct CopySeg {
            uint64_t off;
            size_t len;
            uint8_t* dst;
            bool vram;
        };
        // Slots in the part of the KV memory that is not needed yet, from its end down, in turn for each layer.
        std::vector<std::vector<uint8_t*>> lent(layers.size());
        uint8_t* const kv_top = kv_cache + (size_t) context * kv_pos_bytes;
        uint8_t* const kv_low = kv_cache + (size_t) kv_rows * kv_pos_bytes;
        for (uint8_t* at = kv_top; expert_cache;) {
            uint8_t* const before = at;
            for (size_t i = 0; i < layers.size(); ++i) {
                const Layer& L = layers[i];
                if (!L.is_moe || L.n_vram + (int) lent[i].size() + m.n_used * kMaxRows >= m.n_experts || at < kv_low + L.vram_stride) continue;
                at -= L.vram_stride;
                lent[i].push_back(at);
            }
            if (at == before) break;
        }

        std::vector<CopySeg> segs;
        segs.reserve((size_t) n_moe * 2 * (size_t) m.n_experts);
        size_t voff = 0, hoff = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            Layer& L = layers[i];
            if (!L.is_moe) continue;
            const std::string p = "blk." + std::to_string(L.index) + ".";
            const TensorInfo* up_t = gg.find(p + "ffn_up_exps.weight");
            const TensorInfo* dn_t = gg.find(p + "ffn_down_exps.weight");
            uint8_t* const vram_base = (uint8_t*) vram_expert_arena + voff;
            const int n_lent = (int) lent[i].size();
            L.host_base = host_experts + hoff;
            L.lent = lent[i];

            // Keep the experts the router is most likely to pick in VRAM. Use
            // a calibrated popularity ranking when available, otherwise the
            // score-space routing bias as a static prior; the remaining
            // experts stay resident in host RAM.
            std::vector<int> rank((size_t) m.n_experts);
            std::iota(rank.begin(), rank.end(), 0);
            std::stable_sort(rank.begin(), rank.end(), [&](int a, int b) {
                return L.router_bias_host[(size_t) a] > L.router_bias_host[(size_t) b];
            });
            L.host_slot.assign((size_t) m.n_experts, -1);
            L.spare = vram_base + (size_t) L.n_vram * L.vram_stride;
            L.free_host.clear();
            for (int h = m.n_experts - L.n_vram - n_lent; h < m.n_experts - L.n_vram; ++h) L.free_host.push_back(h);
            L.blob_table_host.assign((size_t) m.n_experts, 0);
            L.heat.assign((size_t) m.n_experts, 0);
            CUDA_CHECK(cudaEventCreateWithFlags(&L.left, cudaEventDisableTiming));
            for (int r = 0; r < m.n_experts; ++r) {
                const int e = rank[(size_t) r];
                uint8_t* dst;
                bool is_vram;
                if (r < L.n_vram + n_lent) {
                    dst = r < L.n_vram ? vram_base + (size_t) r * L.vram_stride : lent[i][(size_t) (r - L.n_vram)];
                    L.blob_table_host[(size_t) e] = (uint64_t) (uintptr_t) dst;
                    is_vram = true;
                } else {
                    const int h = r - L.n_vram - n_lent;
                    dst = L.host_base + (size_t) h * L.host_stride;
                    L.host_slot[(size_t) e] = h;
                    L.blob_table_host[(size_t) e] = 0;
                    is_vram = false;
                }
                const uint64_t up_off = (uint64_t) (up_t->data - gg.map_base) + (uint64_t) e * L.up_size;
                const uint64_t dn_off = (uint64_t) (dn_t->data - gg.map_base) + (uint64_t) e * L.down_size;
                segs.push_back({up_off, (size_t) L.up_size, dst, is_vram});
                segs.push_back({dn_off, (size_t) L.down_size, dst + L.up_size, is_vram});
            }
            CUDA_CHECK(cudaMalloc((void**) &L.blob_table_dev, L.blob_table_host.size() * sizeof(uint64_t)));
            CUDA_CHECK(cudaHostAlloc((void**) &L.blob_table_pinned, L.blob_table_host.size() * sizeof(uint64_t),
                                     cudaHostAllocDefault));
            std::memcpy(L.blob_table_pinned, L.blob_table_host.data(), L.blob_table_host.size() * sizeof(uint64_t));
            CUDA_CHECK(cudaMemcpy(L.blob_table_dev, L.blob_table_pinned, L.blob_table_host.size() * sizeof(uint64_t),
                                  cudaMemcpyHostToDevice));
            voff += (size_t) (L.n_vram + 1) * L.vram_stride;
            hoff += (size_t) (m.n_experts - L.n_vram) * L.host_stride;
        }
        std::sort(segs.begin(), segs.end(), [](const CopySeg& a, const CopySeg& b) { return a.off < b.off; });

        // Stream the expert tensors straight from the file with O_DIRECT and
        // scatter them into the VRAM and host pools. Four sequential readers
        // keep the NVMe queue busy and avoid the slow single-threaded mmap
        // page-fault path.
        int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
        bool direct_io = fd >= 0;
        if (fd < 0) fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "cannot reopen model file for expert loading";
            return false;
        }
        size_t total_copy = 0;
        for (const auto& sg : segs) total_copy += sg.len;
        const int n_readers = (int) std::min<size_t>(4, std::max<size_t>(1, segs.size()));
        std::vector<size_t> cuts((size_t) n_readers + 1, 0);
        {
            size_t acc = 0, next_cut = 0;
            cuts[0] = 0;
            for (size_t i = 0; i < segs.size() && next_cut + 1 < (size_t) n_readers; ++i) {
                acc += segs[i].len;
                const size_t want = total_copy * (next_cut + 1) / (size_t) n_readers;
                if (acc >= want) {
                    cuts[++next_cut] = i + 1;
                }
            }
            while (next_cut < (size_t) n_readers) cuts[++next_cut] = segs.size();
        }
        std::atomic<int> io_fail{0};
        std::atomic<int> cuda_fail{0};
        auto reader = [&](size_t lo, size_t hi) {
            if (lo >= hi) return;
            constexpr size_t kChunk = 4ull << 20;
            void* buf = nullptr;
            if (posix_memalign(&buf, 4096, kChunk) != 0 || !buf) { io_fail.store(1); return; }
            cudaStream_t wst = nullptr;
            if (cudaStreamCreateWithFlags(&wst, cudaStreamNonBlocking) != cudaSuccess) cuda_fail.store(1);
            const uint64_t wlo = segs[lo].off & ~(uint64_t) 4095;
            const uint64_t whi = (segs[hi - 1].off + segs[hi - 1].len + 4095) & ~(uint64_t) 4095;
            size_t si = lo;
            for (uint64_t pos = wlo; pos < whi; pos += kChunk) {
                const size_t want = (size_t) std::min<uint64_t>(kChunk, whi - pos);
                size_t got = 0;
                while (got < want) {
                    const ssize_t r = pread(fd, (uint8_t*) buf + got, want - got, (off_t) (pos + got));
                    if (r <= 0) { if (r < 0) io_fail.store(1); break; }
                    got += (size_t) r;
                }
                if (got == 0) break;
                const uint64_t c_lo = pos, c_hi = pos + got;
                while (si < hi && segs[si].off + segs[si].len <= c_lo) ++si;
                bool any_vram = false;
                for (size_t sj = si; sj < hi; ++sj) {
                    const CopySeg& sg = segs[sj];
                    if (sg.off >= c_hi) break;
                    const uint64_t a = std::max(sg.off, c_lo);
                    const uint64_t b = std::min(sg.off + sg.len, c_hi);
                    if (b <= a) continue;
                    const uint8_t* src = (const uint8_t*) buf + (a - c_lo);
                    uint8_t* dst = sg.dst + (a - sg.off);
                    if (sg.vram) {
                        if (cudaMemcpyAsync(dst, src, (size_t) (b - a), cudaMemcpyHostToDevice, wst) != cudaSuccess)
                            cuda_fail.store(1);
                        any_vram = true;
                    } else {
                        std::memcpy(dst, src, (size_t) (b - a));
                    }
                }
                if (any_vram && wst) {
                    if (cudaStreamSynchronize(wst) != cudaSuccess) cuda_fail.store(1);
                }
                if (got < want) break;
            }
            if (wst) cudaStreamDestroy(wst);
            std::free(buf);
        };
        std::vector<std::thread> readers;
        for (int t = 0; t < n_readers; ++t)
            readers.emplace_back(reader, cuts[(size_t) t], cuts[(size_t) t + 1]);
        for (auto& th : readers) th.join();
        close(fd);
        if (io_fail.load() || cuda_fail.load()) {
            err = std::string("expert loading failed (io=") + (io_fail.load() ? "1" : "0") +
                  ", cuda=" + (cuda_fail.load() ? "1" : "0") + ", direct=" + (direct_io ? "1" : "0") + ")";
            return false;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void Model::print_plan() const {
    size_t dense_mib = dense_bytes >> 20;
    size_t host_mib = host_expert_bytes >> 20;
    size_t vram_mib = vram_expert_bytes >> 20;
    std::printf("nemo: dense %.1f MiB, expert VRAM %.1f MiB, expert RAM %.1f MiB, context %lld\n",
                (double) dense_mib, (double) vram_mib, (double) host_mib, (long long) context);
    int always = 1 << 30, most = 0;
    for (const auto& L : layers) {
        if (!L.is_moe) continue;
        always = std::min(always, L.n_vram);
        most = std::max(most, L.n_vram + (int) L.lent.size());
    }
    std::printf("nemo: experts on card per MoE layer: %d with a full context, up to %d with an empty one, of %d (%d MoE layers)\n",
                always, most, cfg.m.n_experts, n_moe);
}

bool Model::reset_state(std::string& err) {
    (void) err;
    try {
        if (gdp_state) CUDA_CHECK(cudaMemset(gdp_state, 0, (size_t) n_gdp * 24 * 64 * 128 * 4));
        if (gdp_conv) CUDA_CHECK(cudaMemset(gdp_conv, 0, (size_t) n_gdp * 3 * 16896 * 4));
        pos = 0;
        verify_rows = 0;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool Model::save_prefix_state(int64_t pos, std::string& err) {
    try {
        const size_t gdp_bytes = (size_t) n_gdp * 24 * 64 * 128 * 4;
        const size_t conv_bytes = (size_t) n_gdp * 3 * 16896 * 4;
        prefix_gdp_state_.resize(gdp_bytes);
        prefix_gdp_conv_.resize(conv_bytes);
        if (gdp_bytes)
            CUDA_CHECK(cudaMemcpy(prefix_gdp_state_.data(), gdp_state, gdp_bytes, cudaMemcpyDeviceToHost));
        if (conv_bytes)
            CUDA_CHECK(cudaMemcpy(prefix_gdp_conv_.data(), gdp_conv, conv_bytes, cudaMemcpyDeviceToHost));
        prefix_pos_ = pos;
        prefix_state_valid_ = true;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool Model::restore_prefix_state(int64_t pos, std::string& err) {
    try {
        if (!prefix_state_valid_ || prefix_pos_ != pos)
            throw std::runtime_error("prompt prefix state is not available at this position");
        cudaStream_t st = stream;
        const size_t gdp_bytes = prefix_gdp_state_.size();
        const size_t conv_bytes = prefix_gdp_conv_.size();
        if (gdp_bytes)
            CUDA_CHECK(cudaMemcpyAsync(gdp_state, prefix_gdp_state_.data(), gdp_bytes, cudaMemcpyHostToDevice, st));
        if (conv_bytes)
            CUDA_CHECK(cudaMemcpyAsync(gdp_conv, prefix_gdp_conv_.data(), conv_bytes, cudaMemcpyHostToDevice, st));
        pos = prefix_pos_;
        verify_rows = 0;
        CUDA_CHECK(cudaStreamSynchronize(st));
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void Model::clear_prefix_state() {
    prefix_state_valid_ = false;
    prefix_pos_ = -1;
}

bool Model::forward_rows(const int32_t* tokens, int rows, int64_t pos0, bool want_logits, std::string& err) {
    return forward_impl(tokens, rows, pos0, want_logits, false, false, nullptr, err);
}

bool Model::forward_rows_argmax(const int32_t* tokens, int rows, int64_t pos0, int32_t& next, std::string& err) {
    return forward_impl(tokens, rows, pos0, false, false, true, &next, err);
}

bool Model::forward_verify(const int32_t* tokens, int rows, int64_t pos0, std::string& err) {
    return forward_impl(tokens, rows, pos0, false, true, false, nullptr, err);
}

bool Model::settle_verify(int kept_rows, int64_t pos0, std::string& err) {
    try {
        if (!verify_rows || kept_rows < 1 || kept_rows > verify_rows)
            throw std::runtime_error("settle_verify: bad kept row count");
        const m5::GdpShape shape;
        const int conv_cols = 16896;
        const double t_sc0 = g_pt.on ? now_ms() : 0.0;
        if (kept_rows == verify_rows) {
            CUDA_CHECK(cudaMemcpyAsync(gdp_state, gdp_win_state, (size_t) n_gdp * 24 * 64 * 128 * 4,
                                       cudaMemcpyDeviceToDevice, stream));
        } else {
            m5::gdp_commit(gdp_rec_conv, gdp_rec_ab, gdp_state, n_gdp, kept_rows, shape, stream);
        }
        for (int l = 0; l < n_gdp; ++l) {
            m5::gdp_conv_commit(gdp_rec_in + (size_t) l * 16 * conv_cols, conv_cols,
                                (int64_t) kept_rows * conv_cols, gdp_conv + (size_t) l * 3 * conv_cols, 1,
                                kept_rows, shape, stream);
        }
        if (g_pt.on) { g_pt.settle_commit += now_ms() - t_sc0; }
        const double t_st0 = g_pt.on ? now_ms() : 0.0;
        if (drafter.active && !drafter.commit_taps(drafter.tap_buf, kept_rows, pos0, stream, err)) return false;
        if (g_pt.on) { g_pt.settle_taps += now_ms() - t_st0; }
        pos = pos0 + kept_rows;
        verify_rows = 0;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// The layer's mixer (sparse attention or the GDP recurrence) over `rows` <= max_rows rows of `x` at pos0, into `y`.
void Model::run_mixer(const Layer& L, const float* x, float* y, const int32_t* pos_rows, int rows, int64_t pos0,
                      bool verify_window, bool tensor_cores) {
    const auto& m = gg.meta;
    const int E = m.n_embd;
    const int conv_cols = 16896;
    const int gdp_ld = conv_cols + 1536;
    const int abw = 96;
    const int topk = m.idx_topk;
    const m5::GdpShape shape;
    const size_t kv_row = m5::kv_row_bytes(m5::KvFmt::Bf16);
    cudaStream_t st = stream;
    auto quant = [&](const float* in, int n, int ncols) { bk::native_quantize_q8_1(in, xq, n, ncols, st); };
    auto mm = [&](const Mat& w, float* out) { bk::native_mmvq(w.type, w.dev, xq, out, w.n_in, w.n_out, rows, st); };
    if (L.is_attn) {
        quant(x, E, rows);
        if (tensor_cores) mmq_mul(L.attn_q, x, q, 4096, rows);
        else mm(L.attn_q, q);
        bk::layernorm_rows(x, L.idx_q_norm, L.idx_q_bias, rows, E, m.attn_eps, idx_xln, st);
        bk::native_quantize_q8_1(idx_xln, xq_shexp, E, rows, st);
        const bk::Bf16Mat bm[4] = {
            {L.attn_k.dev, xq, k, 256},
            {L.attn_v.dev, xq, v, 256},
            {L.idx_k.dev, xq, idx_kw_raw, 128},
            {L.idx_qb.dev, xq_shexp, idx_q, 512},
        };
        if (rows <= kMaxRows) {
            bk::native_bf16_mmvq_batch(bm, 4, E, rows, st);
        } else {
            for (int i = 0; i < 4; ++i)
                bk::native_bf16_mmvq(bm[i].w, bm[i].x_q8_1, bm[i].y, E, bm[i].n_out, rows, st);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(idx_kw, 144 * 4, idx_kw_raw, 128 * 4, 128 * 4, rows,
                                     cudaMemcpyDeviceToDevice, st));
        f32_gemv(L.idx_proj.dev, x, idx_kw + 128, E, 4, rows, E, 144, st);

        m5::SdsaCache cache, keys_cache;
        cache.kv = kv_cache + (size_t) L.attn_idx * kv_row;
        cache.fmt = m5::KvFmt::Bf16;
        cache.cs = (int64_t) kv_pos_bytes;
        keys_cache.idx = idx_cache + (size_t) L.attn_idx * (size_t) context * m5::kIdxRowBytes;

        m5::kv_store(k, v, 256, pos_rows, rows, cache, st);
        const float head_scale = 1.0f / (std::sqrt(128.f) * std::sqrt(4.f));
        m5::idx_prepare(idx_q, idx_kw, 144, L.idx_k_norm, L.idx_k_bias, m.attn_eps,
                        pos_rows, rows, 4, head_scale, keys_cache, idx_qf, idx_qw, st);
        const int64_t keys = pos0 + rows;
        if (keys > topk) {
            m5::idx_scores(idx_qf, idx_qw, pos_rows, rows, 4, topk, keys_cache, keys, idx_scores, keys, st);
            m5::idx_topk(idx_scores, keys, pos_rows, rows, topk, keys, idx_sel, idx_scratch, st);
        }
        if (rows <= kSplitAttnRows)   // too few rows to fill the GPU with one block each
            m5::sdsa_attend(q, 4096, pos_rows, idx_sel, rows, 16, topk, 1.f / 16.f, cache, keys, attn_scratch, attn_out, st);
        else
            m5::sdsa_attend_rows(q, 4096, pos_rows, idx_sel, rows, 16, topk, 1.f / 16.f, cache, attn_out, st);
        if (tensor_cores) {
            mmq_mul(L.attn_o, attn_out, y, E, rows);
        } else {
            quant(attn_out, 4096, rows);
            mm(L.attn_o, y);
        }
    } else {
        if (!tensor_cores) quant(x, E, rows);
        float* gq = gdp_parts;
        float* gk = gdp_parts + (size_t) rows * 3072;
        float* gv = gdp_parts + (size_t) rows * (3072 + 9216);
        float* gg = gdp_parts + (size_t) rows * (3072 + 9216 + 4608);
        if (tensor_cores) {
            mmq_mul(L.wq, x, proj, gdp_ld, rows);
            mmq_mul(L.wk, x, proj + 3072, gdp_ld, rows, L.wq.type);
            mmq_mul(L.wv, x, proj + 12288, gdp_ld, rows, L.wk.type);
            mmq_mul(L.wgate, x, proj + 16896, gdp_ld, rows, L.wv.type);
        } else if (rows == 1) {
            // One row: the projections are already in proj's row layout; skip
            // the four interleave copies and write the matvecs in place.
            const bk::MvqBatchEntry gdp_mm[4] = {
                {L.wq.type, L.wq.dev, proj, E, 3072},
                {L.wk.type, L.wk.dev, proj + 3072, E, 9216},
                {L.wv.type, L.wv.dev, proj + 12288, E, 4608},
                {L.wgate.type, L.wgate.dev, proj + 16896, E, 1536},
            };
            bk::native_mmvq_batch(gdp_mm, 4, xq, 1, st);
        } else {
            const bk::MvqBatchEntry gdp_mm[4] = {
                {L.wq.type, L.wq.dev, gq, E, 3072},
                {L.wk.type, L.wk.dev, gk, E, 9216},
                {L.wv.type, L.wv.dev, gv, E, 4608},
                {L.wgate.type, L.wgate.dev, gg, E, 1536},
            };
            bk::native_mmvq_batch(gdp_mm, 4, xq, rows, st);
            CUDA_CHECK(cudaMemcpy2DAsync(proj, (size_t) gdp_ld * 4, gq, 3072 * 4, 3072 * 4, rows,
                                         cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpy2DAsync(proj + 3072, (size_t) gdp_ld * 4, gk, 9216 * 4, 9216 * 4, rows,
                                         cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpy2DAsync(proj + 12288, (size_t) gdp_ld * 4, gv, 4608 * 4, 4608 * 4, rows,
                                         cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpy2DAsync(proj + 16896, (size_t) gdp_ld * 4, gg, 1536 * 4, 1536 * 4, rows,
                                         cudaMemcpyDeviceToDevice, st));
        }
        f32_gemv_pair(L.ssm_alpha.dev, L.ssm_beta.dev, x, gdp_ab, gdp_ab + 24, E, 24, 72, rows, E, abw,
                      abw, st);

        float* gstate = gdp_state + (size_t) L.gdp_idx * 24 * 64 * 128;
        float* gconv = gdp_conv + (size_t) L.gdp_idx * 3 * conv_cols;
        float* gconv_out = gdp_conv_out;
        float* gin_copy = gdp_in_copy;
        float* gab = gdp_ab;
        float* gstate_out = gstate;
        if (verify_window) {
            const size_t layer = (size_t) L.gdp_idx;
            gconv_out = gdp_rec_conv + layer * 16 * (size_t) conv_cols;
            gin_copy = gdp_rec_in + layer * 16 * (size_t) conv_cols;
            gab = gdp_rec_ab + layer * 16 * (size_t) abw;
            gstate_out = gdp_win_state + layer * 24 * 64 * 128;
            CUDA_CHECK(cudaMemcpyAsync(gab, gdp_ab, (size_t) rows * abw * 4, cudaMemcpyDeviceToDevice, st));
        }
        m5::gdp_conv_prep(proj, gdp_ld, L.ssm_conv, gconv, rows, shape, gconv_out, gin_copy,
                          gab, abw, L.ssm_a_log, L.ssm_dt_bias, st);
        m5::gdp_scan(gconv_out, gab, abw, gstate, gstate_out, rows, shape, gdp_go, st);
        if (!verify_window)
            m5::gdp_conv_commit(gin_copy, conv_cols, (int64_t) rows * conv_cols, gconv, 1, rows, shape, st);
        m5::gdp_gate_norm(gdp_go, proj + conv_cols, gdp_ld, L.ssm_norm, m.rms_eps, rows, shape,
                          gdp_gn, nullptr, st);
        if (tensor_cores) {
            mmq_mul(L.wo, gdp_gn, y, E, rows);
        } else {
            quant(gdp_gn, 1536, rows);
            mm(L.wo, y);
        }
    }
}

// Moves expert `e` from RAM to VRAM, in order on the stream `load`, and `victim` the other way (-1: there is a free slot).
// The victim's RAM slot may be read once `L.left` has passed.
void Model::swap_expert(Layer& L, int e, int victim, cudaStream_t load) {
    const int hslot = L.host_slot[(size_t) e];
    uint8_t* hp = L.host_base + (size_t) hslot * L.host_stride;
    uint8_t* to = L.spare;
    if (victim < 0) {
        to = L.free_vram.back();
        L.free_vram.pop_back();
        L.free_host.push_back(hslot);
    }
    CUDA_CHECK(cudaStreamWaitEvent(load, L.left, 0));   // the spare slot and `hp` may still be in use
    CUDA_CHECK(cudaMemcpyAsync(to, hp, (size_t) L.blob_size, cudaMemcpyHostToDevice, load));
    L.host_slot[(size_t) e] = -1;
    L.blob_table_host[(size_t) e] = (uint64_t) (uintptr_t) to;
    if (victim < 0) return;
    uint8_t* from = (uint8_t*) (uintptr_t) L.blob_table_host[(size_t) victim];
    CUDA_CHECK(cudaEventRecord(swap_ev, load));
    CUDA_CHECK(cudaStreamWaitEvent(evict_stream, swap_ev, 0));
    CUDA_CHECK(cudaMemcpyAsync(hp, from, (size_t) L.blob_size, cudaMemcpyDeviceToHost, evict_stream));
    CUDA_CHECK(cudaEventRecord(L.left, evict_stream));
    L.leaving.push_back(victim);
    L.host_slot[(size_t) victim] = hslot;
    L.blob_table_host[(size_t) victim] = 0;
    L.spare = from;
}

void Model::set_kv_rows(int64_t rows) {
    rows = std::clamp<int64_t>(rows, 1, context);
    if (rows == kv_rows || !vram_expert_arena) { kv_rows = rows; return; }
    CUDA_CHECK(cudaDeviceSynchronize());
    uint8_t* const old_end = kv_cache + (size_t) kv_rows * kv_pos_bytes;
    uint8_t* const end = kv_cache + (size_t) rows * kv_pos_bytes;
    kv_rows = rows;
    for (Layer& L : layers) {
        if (!L.is_moe) continue;
        L.leaving.clear();
        if (end < old_end) {
            for (uint8_t* p : L.lent) if (p >= end && p < old_end) L.free_vram.push_back(p);
            continue;
        }
        auto taken = [&](const uint8_t* p) { return p >= kv_cache && p < end; };
        std::erase_if(L.free_vram, taken);
        // Every expert in the way goes to RAM, or takes the place of a colder one that goes instead.
        std::vector<int> in_way, others;
        for (int e = 0; e < cfg.m.n_experts; ++e)
            if (const uint8_t* p = (const uint8_t*) (uintptr_t) L.blob_table_host[(size_t) e]) (taken(p) ? in_way : others).push_back(e);
        auto hotter = [&](int a, int b) { return L.heat[(size_t) a] > L.heat[(size_t) b]; };
        std::sort(in_way.begin(), in_way.end(), hotter);
        std::sort(others.begin(), others.end(), hotter);
        auto to_ram = [&](int e) {   // returns the slot it leaves
            uint8_t* p = (uint8_t*) (uintptr_t) L.blob_table_host[(size_t) e];
            const int h = L.free_host.back();
            L.free_host.pop_back();
            CUDA_CHECK(cudaMemcpyAsync(L.host_base + (size_t) h * L.host_stride, p, (size_t) L.blob_size, cudaMemcpyDeviceToHost, stream));
            L.host_slot[(size_t) e] = h;
            L.blob_table_host[(size_t) e] = 0;
            return p;
        };
        if (taken(L.spare)) { L.spare = to_ram(others.back()); others.pop_back(); }
        for (int e : in_way) {
            if (others.empty() || !hotter(e, others.back())) { to_ram(e); continue; }
            uint8_t* to = to_ram(others.back());
            others.pop_back();
            CUDA_CHECK(cudaMemcpyAsync(to, (const void*) (uintptr_t) L.blob_table_host[(size_t) e], (size_t) L.blob_size,
                                       cudaMemcpyDeviceToDevice, stream));
            L.blob_table_host[(size_t) e] = (uint64_t) (uintptr_t) to;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));   // the pinned table is used again
        upload_blob_table(L);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Model::upload_blob_table(Layer& L) {
    std::memcpy(L.blob_table_pinned, L.blob_table_host.data(),
                L.blob_table_host.size() * sizeof(uint64_t));
    copy_words(L.blob_table_dev, L.blob_table_pinned, L.blob_table_host.size() * 2, stream);
}

// Counts the layer's routed experts and moves the hottest missing ones into VRAM, each in place of the coldest expert
// this call does not use. Returns how many moved, and which.
int Model::promote_experts(Layer& L, const int32_t* ids, int rows, cudaStream_t load, int* promoted) {
    const auto& m = gg.meta;
    const bool decode = rows <= kMaxRows;
    if (decode) L.heat_unit *= std::exp2(1.0 / heat_half_life);
    const double w = decode ? L.heat_unit : L.heat_unit * heat_prompt;
    uint8_t used[512] = {};
    int missing[512], n_missing = 0;
    for (int p = 0; p < rows * m.n_used; ++p) {
        const int e = ids[p];
        L.heat[(size_t) e] += w;
        if (!used[e] && L.host_slot[(size_t) e] >= 0) missing[n_missing++] = e;
        used[e] = 1;
    }
    if (L.heat_unit > 1e100) {
        for (double& h : L.heat) h /= L.heat_unit;
        L.heat_unit = 1;
    }
    const int cap = std::min(n_missing, cache_max_swaps);
    std::partial_sort(missing, missing + cap, missing + n_missing,
                      [&](int a, int b) { return L.heat[(size_t) a] > L.heat[(size_t) b]; });
    int n = 0;
    for (; n < cap; ++n) {
        int victim = -1;
        if (!L.free_vram.empty()) {
            swap_expert(L, missing[n], -1, load);
            promoted[n] = missing[n];
            continue;
        }
        for (int x = 0; x < m.n_experts; ++x)
            if (!used[x] && L.host_slot[(size_t) x] < 0 && (victim < 0 || L.heat[(size_t) x] < L.heat[(size_t) victim])) victim = x;
        if (victim < 0 || L.heat[(size_t) victim] >= L.heat[(size_t) missing[n]]) break;
        swap_expert(L, missing[n], victim, load);
        promoted[n] = missing[n];
    }
    if (n) upload_blob_table(L);
    return n;
}

// Starts the copies of some missing experts to the staging ring and plans their launch together with the promoted ones.
// Marks these experts in `is_late`; returns the number of them.
int Model::send_experts(Layer& L, const int32_t* ids, int pairs, const int* promoted, int n_promoted, uint8_t* is_late) {
    const auto& m = gg.meta;
    int rows_of[512] = {}, missing[512], n_missing = 0;
    for (int p = 0; p < pairs; ++p)
        if (!rows_of[ids[p]]++ && L.host_slot[(size_t) ids[p]] >= 0) missing[n_missing++] = ids[p];
    const int want = (int) std::lround(pcie_share * (float) (n_missing + n_promoted)) - n_promoted;
    const int n_sent = std::clamp(want, 0, std::min(n_missing, kLateSlots));
    const int groups = n_promoted + n_sent;
    if (!groups) return 0;
    std::partial_sort(missing, missing + n_sent, missing + n_missing,
                      [&](int a, int b) { return rows_of[a] != rows_of[b] ? rows_of[a] > rows_of[b] : a < b; });

    uint8_t* plan = late.plan_host + (size_t) L.moe_idx * late.plan_bytes;
    uint64_t* ptr = (uint64_t*) plan;
    int32_t* start = (int32_t*) (ptr + kLateGroups);
    int32_t* n_groups = start + kLateGroups + 2;
    int32_t* dst = n_groups + 1;
    int32_t* tok = dst + pairs;
    const int seg = L.moe_idx % kLateSegments;
    if (n_sent) {
        CUDA_CHECK(cudaStreamWaitEvent(expert_stream, late.used[seg], 0));
        CUDA_CHECK(cudaStreamWaitEvent(expert_stream, L.left, 0));
    }
    int entries = 0;
    for (int g = 0; g < groups; ++g) {
        const int e = g < n_promoted ? promoted[g] : missing[g - n_promoted];
        uint8_t* blob = (uint8_t*) (uintptr_t) L.blob_table_host[(size_t) e];
        if (g >= n_promoted) {
            blob = ps.slots + (size_t) (seg * kLateSlots + g - n_promoted) * stream_slot_bytes;
            CUDA_CHECK(cudaMemcpyAsync(blob, L.host_base + (size_t) L.host_slot[(size_t) e] * L.host_stride,
                                       (size_t) L.blob_size, cudaMemcpyHostToDevice, expert_stream));
        }
        is_late[e] = 1;
        ptr[g] = (uint64_t) (uintptr_t) blob;
        start[g] = entries;
        for (int p = 0; p < pairs; ++p)
            if (ids[p] == e) { dst[entries] = p; tok[entries++] = p / m.n_used; }
    }
    start[groups] = start[groups + 1] = entries;
    *n_groups = groups;
    CUDA_CHECK(cudaEventRecord(late.ready, expert_stream));
    return groups;
}

void Model::run_late_experts(Layer& L, int groups, int entries, int pairs) {
    cudaStream_t st = stream;
    const uint8_t* host = late.plan_host + (size_t) L.moe_idx * late.plan_bytes;
    uint8_t* plan = late.plan_dev + (size_t) L.moe_idx * late.plan_bytes;
    const int32_t* start = (const int32_t*) (plan + kLateGroups * 8);
    const int32_t* n_groups = start + kLateGroups + 2;
    copy_words(plan, host, (size_t) (kLateGroups * 2 + kLateGroups + 3 + pairs * 2), st);
    CUDA_CHECK(cudaStreamWaitEvent(st, late.ready, 0));
    bk::native_expert_grouped(L.gpu_layout, (const unsigned long long*) plan, start, n_groups, n_groups + 1,
                              n_groups + 1 + pairs, groups, entries, xq, ex_scratch, expert_out, st, groups);
    CUDA_CHECK(cudaEventRecord(late.used[L.moe_idx % kLateSegments], st));
}

bool Model::draft(const std::vector<int32_t>& text, int64_t pos0, int& n, int32_t* ids, std::string& err) {
    if (const int copied = repeat_draft(text.data(), text.size(), n, ids)) {
        n = copied;
        return true;
    }
    float conf[DraftModel::kMaxDrafts];
    return drafter.draft_block(text.back(), pos0, n, ids, conf, stream, err);
}

bool Model::forward_impl(const int32_t* tokens, int rows, int64_t pos0, bool want_logits, bool verify_window,
                         bool want_argmax, int32_t* argmax_out, std::string& err) {
    try {
        if (rows < 1 || rows > max_rows) throw std::runtime_error("forward_rows: bad row count");
        const auto& m = gg.meta;
        const int E = m.n_embd;
        const int pairs = rows * m.n_used;
        cudaStream_t st = stream;
        need_kv_rows(pos0 + rows);
        const double t_fwd0 = g_pt.on ? now_ms() : 0.0;
        if (g_pt.on) { ++g_pt.calls; g_pt.rows += rows; }
        const bool capture_taps = drafter.active;
        auto capture_tap = [&](int slot, const float* src) {
            if (!capture_taps) return;
            CUDA_CHECK(cudaMemcpy2DAsync(drafter.tap_buf + (size_t) slot * E, (size_t) 5 * E * 4, src, (size_t) E * 4,
                                         (size_t) E * 4, (size_t) rows, cudaMemcpyDeviceToDevice, st));
        };

        for (int r = 0; r < rows; ++r) {
            const uint16_t* erow = (const uint16_t*) (embed_data + (size_t) tokens[r] * E * 2);
            float* dst = emb_host + (size_t) r * E;
            for (int i = 0; i < E; ++i) dst[i] = bf16_to_float(erow[i]);
        }
        CUDA_CHECK(cudaMemcpyAsync(emb_dev, emb_host, (size_t) rows * E * 4, cudaMemcpyHostToDevice, st));
        m5::replicate_streams(emb_dev, rows, E, streams, st);
        for (int r = 0; r < rows; ++r) pos_host[r] = (int32_t) (pos0 + r);
        CUDA_CHECK(cudaMemcpyAsync(pos_dev, pos_host, (size_t) rows * 4, cudaMemcpyHostToDevice, st));

        struct Pending {
            const float* upd = nullptr;
            const float* upd2 = nullptr;
            const float* write = nullptr;
            const float* mix = nullptr;
        } pend;
        auto do_step = [&](const float* rw0, const float* norm0, float* out0,
                           const float* rw1, const float* norm1, float* out1, int nreads) {
            stream_step_nemo(streams, pend.upd, pend.upd2, pend.write, pend.mix, rw0, norm0, out0,
                             rw1, norm1, out1, nreads, m.rms_eps, rows, E, st);
            pend = {};
        };
        auto quant = [&](const float* x, int n, int ncols) {
            bk::native_quantize_q8_1(x, xq, n, ncols, st);
        };
        auto relu2 = [&](float* x, int64_t n) { m5::relu2(x, x, n, 16.f, st); };
        auto mm = [&](const Mat& w, float* y) {
            bk::native_mmvq(w.type, w.dev, xq, y, w.n_in, w.n_out, rows, st);
        };

        for (int il = 0; il < m.n_layers; ++il) {
            Layer& L = layers[(size_t) il];
            if (L.is_moe) {
                do_step(L.hc_moe_read, L.ffn_pre_exp_norm, xr,
                        L.hc_attn_read, L.attn_norm, xa, 2);
            } else {
                do_step(L.hc_attn_read, L.attn_norm, xa, nullptr, nullptr, nullptr, 1);
            }
            if (capture_taps) {
                if (il == 1) capture_tap(0, xa);
                else if (il == 11) capture_tap(1, xa);
                else if (il == 20) capture_tap(2, xa);
                else if (il == 30) capture_tap(3, xa);
            }

            run_mixer(L, xa, upd, pos_dev, rows, pos0, verify_window);
            pend = {upd, nullptr, L.hc_attn_write, L.hc_attn_mix_diag};

            if (!L.ffn_norm) continue;

            do_step(L.hc_ffn_read, L.ffn_norm, xf, nullptr, nullptr, nullptr, 1);
            if (L.is_moe)
                bk::native_quantize_q8_1(xf, xq_shexp, E, rows, st);

            if (!L.is_moe) {
                quant(xf, E, rows);
                mm(L.ffn_up, ff_h);
                relu2(ff_h, (int64_t) rows * 12288);
                quant(ff_h, 12288, rows);
                mm(L.ffn_down, upd);
                pend = {upd, nullptr, L.hc_ffn_write, L.hc_ffn_mix_diag};
                continue;
            }

            // Router and latent projection from the shortcut xr. Queue the expert
            // output clear before the router sync so it is not on the refill path.
            CUDA_CHECK(cudaMemsetAsync(expert_out, 0, (size_t) pairs * m.latent * 4, st));
            const double t_router0 = g_pt.on ? now_ms() : 0.0;
            bk::RouterArgs ra;
            ra.n_expert = m.n_experts;
            ra.n_embd = E;
            ra.k = m.n_used;
            ra.weight_scale = m.expert_scale;
            ra.gate = bk::RouterGate::Sigmoid;
            bk::router(xr, L.router.dev, L.router_bias, rows, ra, router_logits, ids_dev, weights_dev, st);
            copy_words(ids_host, ids_dev, (size_t) pairs, st);
            quant(xr, E, rows);
            mm(L.latent_down, latent);
            copy_words(latent_host, latent, (size_t) rows * m.latent, st);
            CUDA_CHECK(cudaEventRecord(router_done, st));
            // Queue GPU-expert input quantization and the initial plan, and start the
            // shared expert, before the CPU waits for the router ids on the side stream:
            // the cache decision then overlaps this GPU work instead of stalling it.
            bk::native_quantize_q8_1(latent, xq, m.latent, rows, st);
            const int cap_groups_pre = std::min(pairs, m.n_experts);
            if (L.gpu_grouped_ok)
                bk::moe_plan(ids_dev, rows, m.n_used, m.n_experts,
                             (const unsigned long long*) L.blob_table_dev,
                             (unsigned long long*) ex_ptr, ex_start, ex_n, ex_dst, ex_tok, st);
            bool shared_early = L.gpu_grouped_ok;
            if (shared_early) {
                bk::native_mmvq(L.shexp_up.type, L.shexp_up.dev, xq_shexp, ff_h, E, 4096, rows, st);
                relu2(ff_h, (int64_t) rows * 4096);
                bk::native_quantize_q8_1(ff_h, xq_shexp, 4096, rows, st);
                bk::native_mmvq(L.shexp_down.type, L.shexp_down.dev, xq_shexp, shared_out, 4096, E, rows, st);
            }
            event_sync_spin(router_done);
            const double t_router1 = g_pt.on ? now_ms() : 0.0;
            if (g_pt.on) g_pt.router += t_router1 - t_router0;

            int n_swaps = 0;
            const double t_cache0 = g_pt.on ? now_ms() : 0.0;
            const double t_swap0 = g_pt.on ? now_ms() : 0.0;
            const bool split = L.gpu_grouped_ok && late.plan_dev;
            int promoted[512];
            uint8_t is_late[512] = {};
            if (!L.leaving.empty()) {   // the last call's evictions: is one of them needed again before it is in RAM?
                bool needed = false;
                for (int p = 0; p < pairs && !needed; ++p)
                    needed = std::find(L.leaving.begin(), L.leaving.end(), ids_host[p]) != L.leaving.end();
                if (needed) event_sync_spin(L.left);
                L.leaving.clear();
            }
            if (expert_cache) n_swaps = promote_experts(L, ids_host, rows, split ? expert_stream : st, promoted);
            const int n_late = split ? send_experts(L, ids_host, pairs, promoted, n_swaps, is_late) : 0;

            if (g_pt.on) {
                const double t_c1 = now_ms();
                g_pt.swaps += t_c1 - t_swap0;
                g_pt.cache_lookup += t_c1 - t_cache0;
                g_pt.swaps_n += n_swaps;
            }
            int n_gpu_sel = 0, n_late_sel = 0, n_cpu_sel = 0;
            uint8_t gpu_seen[512] = {};
            int n_gpu_groups = 0;
            for (int p = 0; p < pairs; ++p) {
                const int e = ids_host[p];
                if (is_late[e]) {
                    ++n_late_sel;
                } else if (L.host_slot[(size_t) e] < 0) {
                    ++n_gpu_sel;
                    if (!gpu_seen[e]) { gpu_seen[e] = 1; ++n_gpu_groups; }
                } else {
                    ++n_cpu_sel;
                }
            }

            const double t_cpuprep0 = g_pt.on ? now_ms() : 0.0;

            int nj = 0;
            int host_pairs = 0;
            unsigned long long host_mask0 = 0, host_mask1 = 0;
            basalt::kernels::cpu::ExpertJobMulti jobs[kMaxPromptPairs];
            const double t_pool0 = g_pt.on ? now_ms() : 0.0;
            bool pool_started = false;
            bool pool_sync = false;
            if (max_pairs > 128) std::fill_n(host_map_host, (size_t) pairs, -1);
            if (n_cpu_sel > 0) {
                const double t_cl0 = g_pt.on ? now_ms() : 0.0;
                const double t_cl1 = t_cl0;   // latent_host is ready: router_done comes after it
                if (g_pt.on) g_pt.copy_latent += t_cl1 - t_cl0;
                for (int r = 0; r < rows; ++r)
                    bk::cpu::native_quant_act(L.cpu_fmt, latent_host + (size_t) r * m.latent,
                                              act_host + (size_t) r * 8192);
                if (g_pt.on) g_pt.quant_act += now_ms() - t_cl1;
                const double t_jb0 = g_pt.on ? now_ms() : 0.0;
                int last_job[512];
                std::fill(last_job, last_job + 512, -1);
                for (int p = 0; p < pairs; ++p) {
                    const int e = ids_host[p];
                    if (is_late[e] || L.host_slot[(size_t) e] < 0) continue;
                    if (p < 64) host_mask0 |= 1ull << p;
                    else host_mask1 |= 1ull << (p - 64);
                    if (max_pairs > 128) host_map_host[p] = host_pairs;
                    int ji = last_job[e];
                    if (ji < 0 || jobs[ji].nt >= basalt::kernels::cpu::MAXT) {
                        ji = nj++;
                        last_job[e] = ji;
                        auto& job = jobs[ji];
                        job = {};
                        job.blob = L.host_base + (size_t) L.host_slot[(size_t) e] * L.host_stride;
                        job.nt = 0;
                    }
                    auto& job = jobs[ji];
                    const int t = job.nt++;
                    job.nact[t] = act_host + (size_t) (p / m.n_used) * 8192;
                    job.out[t] = expert_out_host + (size_t) host_pairs * m.latent;
                    ++host_pairs;
                }
                if (g_pt.on) g_pt.job_build += now_ms() - t_jb0;
                if (nj > 0) {
                    if (nj <= basalt::kernels::cpu::ExpertPool::kMaxSplitMulti)
                        pool_started = pool->start_split_multi_native(L.cpu_fmt, jobs, nj);
                    else
                        pool_sync = true;
                }
            }

            if (g_pt.on) {
                g_pt.cpu_prep += now_ms() - t_cpuprep0;
                g_pt.cpu_jobs += n_cpu_sel;
                g_pt.gpu_jobs += n_gpu_sel;
                g_pt.late_jobs += n_late_sel;
            }

            // Host pool workers run while the GPU takes the shared expert, swap copies and
            // grouped expert kernels.
            const double t_gpulaunch0 = g_pt.on ? now_ms() : 0.0;
            if (n_gpu_sel > 0) {
                if (L.gpu_grouped_ok) {
                    const int cap_groups = cap_groups_pre;
                    if (n_swaps > 0 && !split)
                        bk::moe_plan(ids_dev, rows, m.n_used, m.n_experts,
                                     (const unsigned long long*) L.blob_table_dev,
                                     (unsigned long long*) ex_ptr, ex_start, ex_n, ex_dst, ex_tok, st);
                    bk::native_expert_grouped(L.gpu_layout, (const unsigned long long*) ex_ptr, ex_start, ex_n,
                                              ex_dst, ex_tok, cap_groups, pairs, xq, ex_scratch, expert_out, st,
                                              n_gpu_groups);
                } else {
                    for (int p = 0; p < pairs; ++p) {
                        int e = ids_host[p];
                        if (L.host_slot[(size_t) e] >= 0) continue;
                        const int r = p / m.n_used;
                        const uint8_t* blob = (const uint8_t*) (uintptr_t) L.blob_table_host[(size_t) e];
                        bk::native_quantize_q8_1(latent + (size_t) r * m.latent, xq, m.latent, 1, st);
                        bk::native_mmvq(L.up_type, blob, xq, ff_h, m.latent, 4096, 1, st);
                        relu2(ff_h, 4096);
                        bk::native_quantize_q8_1(ff_h, xq, 4096, 1, st);
                        bk::native_mmvq(L.down_type, blob + L.up_size, xq,
                                        expert_out + (size_t) p * m.latent, 4096, m.latent, 1, st);
                    }
                }
            }

            if (n_late > 0) run_late_experts(L, n_late, n_late_sel, pairs);

            // Shared expert on the GPU while the host pool handles the host experts.
            if (!shared_early) {
                bk::native_mmvq(L.shexp_up.type, L.shexp_up.dev, xq_shexp, ff_h, E, 4096, rows, st);
                relu2(ff_h, (int64_t) rows * 4096);
                bk::native_quantize_q8_1(ff_h, xq_shexp, 4096, rows, st);
                bk::native_mmvq(L.shexp_down.type, L.shexp_down.dev, xq_shexp, shared_out, 4096, E, rows, st);
            }

            const double t_gpulaunch1 = g_pt.on ? now_ms() : 0.0;

            if (g_pt.on) g_pt.gpu_launch += t_gpulaunch1 - t_gpulaunch0;
            if (pool_sync) pool->run_split_multi_native(L.cpu_fmt, jobs, nj);
            if (pool_started) pool->finish_split_multi_native();
            const double t_pool1 = g_pt.on ? now_ms() : 0.0;
            if (g_pt.on) g_pt.cpu_pool += t_pool1 - t_pool0;
            if (host_pairs > 0) {
                copy_words(host_expert_out, expert_out_host, (size_t) host_pairs * m.latent, st);
            }
            if (max_pairs > 128) {
                copy_words(host_map_dev, host_map_host, (size_t) pairs, st);
                m5::latent_combine_map(expert_out, host_expert_out, host_map_dev, weights_dev, rows, m.n_used,
                                       m.latent, L.routed_norm, m.rms_eps, latent_norm, st);
            } else {
                m5::latent_combine_mask(expert_out, host_expert_out, host_mask0, host_mask1, weights_dev, rows, m.n_used,
                                        m.latent, L.routed_norm, m.rms_eps, latent_norm, st);
            }
            quant(latent_norm, m.latent, rows);
            mm(L.latent_up, latent_up_out);
            if (g_pt.on) g_pt.result_merge += now_ms() - t_pool1;

            pend = {shared_out, latent_up_out, L.hc_ffn_write, L.hc_ffn_mix_diag};
        }

        do_step(hc_head_read, output_norm, hidden_out, nullptr, nullptr, nullptr, 1);
        if (capture_taps) capture_tap(4, hidden_out);
        if (verify_window) {
            const double t_vh0 = g_pt.on ? now_ms() : 0.0;
            quant(hidden_out, E, rows);
            bk::native_mmvq(head.type, head.dev, xq, verify_logits, E, m.n_vocab, rows, st);
            row_argmax(verify_logits, rows, m.n_vocab, verify_argmax_dev, argmax_vals, argmax_idx, st);
            CUDA_CHECK(cudaMemcpyAsync(verify_argmax_host, verify_argmax_dev, (size_t) rows * 4,
                                       cudaMemcpyDeviceToHost, st));
            stream_sync_spin(st);
            if (g_pt.on) {
                const double t_end = now_ms();
                g_pt.final_sync += t_vh0 - t_fwd0;
                g_pt.verify_head += t_end - t_vh0;
                g_pt.total += t_end - t_fwd0;
            }
            verify_rows = rows;
            return true;
        }
        if (want_argmax) {
            const float* hlast = hidden_out + (size_t) (rows - 1) * E;
            quant(hlast, E, 1);
            bk::native_mmvq(head.type, head.dev, xq, logits, E, m.n_vocab, 1, st);
            row_argmax(logits, 1, m.n_vocab, argmax_dev, argmax_vals, argmax_idx, st);
            CUDA_CHECK(cudaMemcpyAsync(argmax_host, argmax_dev, 4, cudaMemcpyDeviceToHost, st));
        } else if (want_logits) {
            const float* hlast = hidden_out + (size_t) (rows - 1) * E;
            quant(hlast, E, 1);
            bk::native_mmvq(head.type, head.dev, xq, logits, E, m.n_vocab, 1, st);
            CUDA_CHECK(cudaMemcpyAsync(logits_host, logits, (size_t) m.n_vocab * 4, cudaMemcpyDeviceToHost, st));
        }
        if (capture_taps) {
            if (!drafter.commit_taps(drafter.tap_buf, rows, pos0, st, err)) return false;
        }
        const double t_sync0 = g_pt.on ? now_ms() : 0.0;
        stream_sync_spin(st);
        if (want_argmax) *argmax_out = argmax_host[0];
        if (g_pt.on) {
            const double t_end = now_ms();
            g_pt.final_sync += t_end - t_sync0;
            g_pt.total += t_end - t_fwd0;
        }
        pos = pos0 + rows;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

}  // namespace nemo
