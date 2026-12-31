#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace nemo {

// Drafts copied text: finds the longest end of `text` (kRepeatMatch to kMaxRepeat tokens) that also stands earlier in it
// and drafts what followed there, one token less than matched. Returns the number of drafts, 0 without such a place.
constexpr int kRepeatMatch = 5, kMaxRepeat = 8;
int repeat_draft(const int32_t* text, size_t n, int max_drafts, int32_t* out);

// DFlash2 block drafter for NemoChonk (Qwen3-like 5-layer model with 4-tap
// grouped dynamic convolutions and a CandidateSelector linear-chain walk).
class DraftModel {
public:
    static constexpr int kLayers = 5;
    static constexpr int kHeads = 24;
    static constexpr int kKvHeads = 8;
    static constexpr int kHeadDim = 128;
    static constexpr int kHidden = 3072;
    static constexpr int kFfn = 12288;
    static constexpr int kVocab = 262144;
    static constexpr int kDraftVocab = 65536;  // only these (the common ones) are drafted: a quarter of the head to read
    static constexpr int kBlock = 8;    // the drafter was trained with 16; rows past the drafts cost more than they add
    static constexpr int kMaskToken = 999;
    static constexpr int kConvGroup = 16;
    static constexpr int kConvTaps = 4;
    static constexpr int kDyn = 2 * kConvTaps * (kHidden / kConvGroup);  // 1536
    static constexpr int kRank = 256;
    static constexpr int kTopK = 32;
    static constexpr int kTaps = 5;
    static constexpr int kMaxDrafts = 7;  // kMaxRows - 1
    static constexpr float kEps = 1e-6f;
    static constexpr float kTheta = 10000.0f;

    struct Mat {
        void* dev = nullptr;
        int n_in = 0;
        int n_out = 0;
    };

    struct Layer {
        Mat q, k, v, o, gate, up, down, conv_a, conv_f;
        const float* in_norm = nullptr;
        const float* post_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* base_a = nullptr;  // [2][4][H]
        const float* base_f = nullptr;
        uint16_t* ring_k = nullptr;
        uint16_t* ring_v = nullptr;
        int ring_cap = 0;
    };

    bool active = false;

    Mat fc;
    Mat hidden_proj;
    const float* hidden_norm = nullptr;
    const float* norm_w = nullptr;
    const uint16_t* pred_cb = nullptr;  // device BF16 [vocab][rank]
    const uint16_t* succ_cb = nullptr;
    Layer layers[kLayers];

    // target-owned handles used without copying
    const uint16_t* embed_bf16 = nullptr;
    const void* head_w = nullptr;
    int head_type = 0;

    // device scratch
    float* tap_buf = nullptr;  // [kMaxRows][kTaps * H]
    float* ctx_fc = nullptr;   // [kMaxRows][H]
    float* ctx_norm = nullptr; // [kMaxRows][H]
    float* ctx_k = nullptr;    // [kMaxRows][kv_dim]
    float* ctx_v = nullptr;
    int32_t* pos3 = nullptr;   // [kBlock][3]
    uint8_t* xq = nullptr;     // activation q8_1 scratch (largest matrix input)
    size_t xq_bytes = 0;

    // block scratch (16 rows)
    float* x = nullptr;        // [16][H]
    float* xn = nullptr;       // [16][H]
    float* dyn = nullptr;      // [16][kDyn]
    float* conv_y = nullptr;   // [16][H]
    float* tmp = nullptr;      // [16][H]
    float* q = nullptr;        // [16][q_dim]
    float* k = nullptr;        // [16][kv_dim]
    float* v = nullptr;
    float* qo = nullptr;       // [16][q_dim]
    float* attn = nullptr;     // [16][q_dim]
    float* h = nullptr;        // [16][kFfn]
    float* gate = nullptr;     // [16][kFfn]
    float* up = nullptr;       // [16][kFfn]
    float* dnorm = nullptr;    // [kMaxDrafts][H]
    float* dlogits = nullptr;  // [kMaxDrafts][kVocab]
    float* dsel = nullptr;     // [kMaxDrafts][kRank]
    float* dlp = nullptr;      // [kMaxDrafts][kLogprobStride]
    float* dlp_scratch = nullptr;
    float* dattn_scratch = nullptr;
    size_t dattn_scratch_floats = 0;
    int32_t* tok_dev = nullptr;     // [kBlock]
    int32_t* ids_dev = nullptr;     // [kMaxDrafts]
    float* conf_dev = nullptr;      // [kMaxDrafts]
    int32_t* ids_host = nullptr;    // pinned
    float* conf_host = nullptr;     // pinned
    int32_t* pos_host = nullptr;    // pinned [kBlock][3] for context commits
    int32_t* block_pos_host = nullptr; // pinned [kBlock][3] for draft blocks
    int32_t* tok_host = nullptr;    // pinned [kBlock]
    float* emb_host = nullptr;      // pinned [kBlock][H]

    std::vector<void*> dev_allocs;
    size_t weight_bytes = 0;
    size_t scratch_bytes = 0;

    ~DraftModel() { destroy(); }
    void destroy();

    // Loads the safetensors drafter; must be called after the target head and
    // embedding table are available. Matrices are quantized to 4 bits.
    bool load(const std::string& dir, const uint16_t* target_embed, const void* target_head, int target_head_type,
              int context, int max_rows, cudaStream_t stream, std::string& err);

    // Drops draft-ring context before `pos` (used after restoring a prompt prefix).
    void reset_ring_state(int64_t pos) { ring_valid_from_ = pos; }

    // Projects target tap rows ([rows][kTaps*H] fp32 at positions pos0 ..) into
    // every draft layer's K/V ring.
    bool commit_taps(const float* taps_dev, int rows, int64_t pos0, cudaStream_t stream, std::string& err);

    // Runs one 16-row draft block for `anchor` at position pos0 and returns
    // up to `n_drafts` (<= kMaxDrafts) selected draft token ids plus confidences.
    // `n_drafts` becomes the number worth verifying: those reached with a
    // probability of at least `min_reach`.
    float min_reach = 0.35f;
    bool draft_block(int32_t anchor, int64_t pos0, int& n_drafts, int32_t* out_ids, float* out_conf,
                     cudaStream_t stream, std::string& err);


private:
    void* alloc_dev(size_t bytes);
    int max_rows_ = 0;
    int64_t ring_valid_from_ = 0;
};

}  // namespace nemo
