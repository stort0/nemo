#pragma once

#include "gguf.hpp"
#include "draft.hpp"

#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace nemo {

struct Mat {
    const void* dev = nullptr;
    int type = -1;
    int n_in = 0;
    int n_out = 0;
};

struct F32Mat {
    const float* dev = nullptr;
    int n_in = 0;
    int n_out = 0;
};

struct Layer {
    int index = 0;
    bool is_attn = false;
    bool is_moe = false;
    int gdp_idx = -1;
    int attn_idx = -1;
    int moe_idx = -1;

    // ports (processed hyper-connection weights)
    const float *hc_attn_read = nullptr, *hc_attn_write = nullptr, *hc_attn_mix_diag = nullptr;
    const float *hc_ffn_read = nullptr, *hc_ffn_write = nullptr, *hc_ffn_mix_diag = nullptr;
    const float *hc_moe_read = nullptr;
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *ffn_pre_exp_norm = nullptr;

    // mixer projections
    Mat wq, wk, wv, wo, wgate;
    F32Mat ssm_alpha, ssm_beta;
    const float* ssm_conv = nullptr;
    const float* ssm_a_log = nullptr;
    const float* ssm_dt_bias = nullptr;
    const float* ssm_norm = nullptr;

    // sparse attention
    Mat attn_q, attn_k, attn_v, attn_o;
    Mat idx_k, idx_qb;
    F32Mat idx_proj;
    const float *idx_q_norm = nullptr, *idx_q_bias = nullptr;
    const float *idx_k_norm = nullptr, *idx_k_bias = nullptr;

    // dense MLP
    Mat ffn_up, ffn_down;

    // MoE
    F32Mat router;
    const float* router_bias = nullptr;
    std::vector<float> router_bias_host;
    Mat latent_down, latent_up;
    const float* routed_norm = nullptr;
    Mat shexp_up, shexp_down;
    int up_type = -1, down_type = -1;
    uint64_t up_size = 0, down_size = 0, blob_size = 0;
    uint64_t vram_stride = 0, host_stride = 0;
    int n_vram = 0;
    int spare_vram_slot = -1;
    uint8_t* vram_base = nullptr;
    uint8_t* host_base = nullptr;
    std::vector<int32_t> host_slot;  // logical expert id -> host buffer slot, or -1 if in VRAM
    std::vector<int32_t> vram_slot;  // logical expert id -> VRAM blob slot, or -1 if in host RAM
    std::vector<uint64_t> blob_table_host;
    uint64_t* blob_table_pinned = nullptr;
    std::vector<uint32_t> use_count;
    std::vector<uint32_t> last_use;
    uint64_t* blob_table_dev = nullptr;
    basalt::kernels::NativeExpertLayout gpu_layout;
    bool gpu_grouped_ok = false;
    basalt::kernels::cpu::NativeFmt cpu_fmt;
    bool cpu_fmt_ok = false;
};

struct Config {
    GgufMeta m;
    int64_t context = 8192;
    size_t ram_budget = 0;
    size_t vram_budget = 0;  // 0: use free device memory
    int prompt_chunk = 64;   // rows processed per prompt forward chunk (default 64)
    std::string draft_dir;   // optional DFlash2 drafter directory
};

class Model {
public:
    static constexpr int kMaxRows = 8;              // decode / verify window rows
    static constexpr int kMaxPromptRows = 320;      // maximum prefill chunk rows
    static constexpr int kMaxPromptPairs = kMaxPromptRows * 10;
    Config cfg;
    int max_rows = kMaxRows;
    int max_pairs = kMaxRows * 10;
    bool expert_cache = true;
    int cache_threshold = 2;
    int cache_max_swaps = 6;
    int cache_max_swaps_batch = 4;
    const GgufMeta& meta() const { return cfg.m; }

    std::vector<Layer> layers;
    int n_gdp = 0, n_attn = 0, n_moe = 0;

    // token embedding (mmap of file) and head
    const uint8_t* embed_data = nullptr;
    const float* output_norm = nullptr;
    const float* hc_head_read = nullptr;
    Mat head;

    // arenas
    std::vector<void*> dev_allocs;
    void* dense_arena = nullptr;
    size_t dense_bytes = 0;
    void* state_arena = nullptr;
    size_t state_bytes = 0;
    void* scratch_arena = nullptr;
    size_t scratch_bytes = 0;
    void* vram_expert_arena = nullptr;
    size_t vram_expert_bytes = 0;
    uint8_t* host_experts = nullptr;
    size_t host_expert_bytes = 0;
    bool host_experts_registered = false;
    cudaEvent_t swap_ev = nullptr;
    cudaEvent_t swap_d2h_ev = nullptr;

    // device state / caches
    float* gdp_state = nullptr;   // [n_gdp][heads][64][128]
    float* gdp_conv = nullptr;    // [n_gdp][3][conv_cols]
    uint8_t* kv_cache = nullptr;  // [n_attn][ctx][kv_row_bytes(Bf16)]
    uint8_t* idx_cache = nullptr; // [n_attn][ctx][132]
    int64_t context = 0;
    int64_t pos = 0;

    // scratch (device)
    float *streams = nullptr, *emb_dev = nullptr, *xa = nullptr, *xr = nullptr, *xf = nullptr;
    float *upd = nullptr, *shared_out = nullptr, *latent_up_out = nullptr, *hidden_out = nullptr;
    float *proj = nullptr, *gdp_parts = nullptr, *gdp_conv_out = nullptr, *gdp_in_copy = nullptr, *gdp_ab = nullptr;
    float *gdp_go = nullptr, *gdp_gn = nullptr;
    float *q = nullptr, *k = nullptr, *v = nullptr, *attn_out = nullptr;
    float *idx_kw = nullptr, *idx_kw_raw = nullptr, *idx_q = nullptr, *idx_xln = nullptr, *idx_qf = nullptr, *idx_qw = nullptr;
    float *idx_scores = nullptr;
    int32_t* idx_sel = nullptr;
    void* idx_scratch = nullptr;
    float *router_logits = nullptr, *latent = nullptr, *latent_norm = nullptr;
    float *expert_out = nullptr, *ff_h = nullptr;
    float* host_expert_out = nullptr;
    float *logits = nullptr;
    float* verify_logits = nullptr;    // [kMaxRows][n_vocab] when drafting
    int32_t* verify_argmax_dev = nullptr;
    int32_t* verify_argmax_host = nullptr;
    // two-stage row argmax scratch (also used for greedy decode without logits copy)
    float* argmax_vals = nullptr;     // [kMaxRows][kRowArgmaxParts]
    int32_t* argmax_idx = nullptr;    // [kMaxRows][kRowArgmaxParts]
    int32_t* argmax_dev = nullptr;    // [kMaxRows]
    int32_t* argmax_host = nullptr;   // pinned [kMaxRows]
    int verify_rows = 0;
    // verification-window GDP records (deferred rollback via gdp_commit)
    float* gdp_win_state = nullptr;
    float* gdp_rec_conv = nullptr;     // [n_gdp][16][conv_cols]
    float* gdp_rec_in = nullptr;       // [n_gdp][16][conv_cols]
    float* gdp_rec_ab = nullptr;       // [n_gdp][16][96]
    uint8_t* xq = nullptr;
    uint8_t* xq_shexp = nullptr;  // separate q8_1 scratch for the shared expert
    size_t xq_bytes = 0;
    uint64_t* ex_ptr = nullptr;
    int32_t *ex_start = nullptr, *ex_n = nullptr, *ex_dst = nullptr, *ex_tok = nullptr;
    void* ex_scratch = nullptr;
    size_t ex_scratch_bytes = 0;
    int32_t* pos_dev = nullptr;
    int32_t* ids_dev = nullptr;
    float* weights_dev = nullptr;

    // host pinned / temporary
    float* emb_host = nullptr;
    float* router_logits_host = nullptr;
    float* latent_host = nullptr;
    float* expert_out_host = nullptr;
    float* logits_host = nullptr;
    int32_t* ids_host = nullptr;
    int32_t* pos_host = nullptr;
    uint8_t* act_host = nullptr;
    int32_t* host_map_host = nullptr;  // pinned slot -> host expert output row map (chunks above 128 pairs)
    int32_t* host_map_dev = nullptr;

    basalt::kernels::cpu::ExpertPool* pool = nullptr;
    int pool_workers = 8;

    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;  // side stream for small blocking D2H reads
    cudaEvent_t latent_ev = nullptr;
    cudaEvent_t latent_copy_done = nullptr;
    cudaEvent_t router_ev = nullptr;
    cudaEvent_t router_ids_done = nullptr;
    bool latent_copy_pending = false;

    // optional DFlash2 drafter
    DraftModel drafter;
    bool has_draft() const { return drafter.active; }

    // gguf mapping must outlive loading (embed points into it; everything else copied)
    GgufFile gg;

    ~Model();
    bool load(const std::string& path, const Config& cfg, std::string& err);
    void destroy();
    bool reset_state(std::string& err);
    // Prompt-prefix state cache: GDP recurrent/convolution state plus the expert-cache placement it was
    // computed under. KV/index caches are position-addressed and reused in place.
    bool save_prefix_state(int64_t pos, std::string& err);
    bool restore_prefix_state(int64_t pos, std::string& err);
    void clear_prefix_state();
    bool forward_rows(const int32_t* tokens, int rows, int64_t pos0, bool want_logits, std::string& err);
    bool forward_token(int32_t token, int64_t position, std::string& err) {
        return forward_rows(&token, 1, position, true, err);
    }
    // Greedy next-token path: computes argmax of the last row's logits on the GPU
    // and transfers only the token id.
    bool forward_rows_argmax(const int32_t* tokens, int rows, int64_t pos0, int32_t& next, std::string& err);
    bool forward_token_argmax(int32_t token, int64_t position, int32_t& next, std::string& err) {
        return forward_rows_argmax(&token, 1, position, next, err);
    }
    // Batched speculative verification: computes argmax for every row and
    // records GDP state inputs for rollback. pos is advanced by settle_verify.
    bool forward_verify(const int32_t* tokens, int rows, int64_t pos0, std::string& err);
    bool settle_verify(int kept_rows, int64_t pos0, std::string& err);
    int32_t verify_argmax(int row) const { return verify_argmax_host[row]; }
    const float* logits_ptr() const { return logits_host; }
    void print_plan() const;

private:
    struct SwapEvent {
        int layer = 0;
        int expert = 0;
        int victim = 0;
        int hslot = 0;
        int vslot = 0;
        int spare = 0;
    };
    struct SavedLayerCache {
        int spare_vram_slot = -1;
        std::vector<int32_t> host_slot;
        std::vector<int32_t> vram_slot;
        std::vector<uint64_t> blob_table_host;
        std::vector<uint32_t> use_count;
        std::vector<uint32_t> last_use;
    };
    std::vector<SwapEvent> swap_log_;
    std::vector<uint8_t> prefix_gdp_state_, prefix_gdp_conv_;
    std::vector<SavedLayerCache> prefix_layers_;
    int64_t prefix_pos_ = -1;
    bool prefix_state_valid_ = false;
    bool load_dense();
    bool setup_experts(const std::string& path, std::string& err);
    bool setup_scratch(std::string& err);
    bool forward_impl(const int32_t* tokens, int rows, int64_t pos0, bool want_logits, bool verify_window,
                      bool want_argmax, int32_t* argmax_out, std::string& err);
    void* alloc_dev(size_t bytes);
};

}  // namespace nemo
