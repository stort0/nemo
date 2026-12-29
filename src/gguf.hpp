#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace nemo {

enum GgmlType : uint32_t {
    GGML_TYPE_F32 = 0,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ3_S = 21,
    GGML_TYPE_IQ2_S = 22,
    GGML_TYPE_IQ4_XS = 23,
    GGML_TYPE_IQ1_M = 29,
    GGML_TYPE_BF16 = 30,
};

struct TensorInfo {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> dims;  // GGUF order: dims[0] is the contiguous dimension
    uint64_t offset = 0;         // relative to data_start
    uint64_t bytes = 0;
    const uint8_t* data = nullptr;
};

struct GgufMeta {
    std::string arch;
    int n_layers = 0;
    int n_embd = 0;
    int n_head = 0;
    int n_vocab = 0;
    int n_experts = 0;
    int n_used = 0;
    int n_shared = 0;
    int latent = 0;
    int idx_heads = 0;
    int idx_dim = 0;
    int idx_topk = 0;
    int ssm_conv = 0;
    int ssm_groups = 0;
    int ssm_state = 0;
    int ssm_inner = 0;
    int ssm_rank = 0;
    int hc_count = 0;
    float rms_eps = 1e-5f;
    float attn_eps = 1e-5f;
    float idx_eps = 1e-6f;
    float expert_scale = 1.0f;
    bool expert_norm = false;
    int expert_gating = 0;
    std::string router_bias_space;
    int bos_id = 1;
    int eos_id = 2;
    int pad_id = 11;
    int unk_id = 0;
    bool add_bos = true;
    bool add_eos = false;
    std::vector<int> head_kv;
    std::vector<int> ffn_len;
    std::vector<int> expert_ff_len;

    std::string tok_model;
    std::string tok_pre;
    std::string vocab_json;
    std::string merges_txt;
    std::string types_json;
    std::string chat_template;
};

struct GgufFile {
    GgufMeta meta;
    uint64_t data_start = 0;
    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string, size_t> index;

    int fd = -1;
    uint8_t* map_base = nullptr;
    size_t map_size = 0;

    ~GgufFile();
    bool open(const std::string& path, std::string& err);
    const TensorInfo* find(const std::string& name) const;
};

size_t ggml_row_bytes(uint32_t type, uint64_t n_elems);
size_t ggml_type_size(uint32_t type);
size_t ggml_blck_size(uint32_t type);

}  // namespace nemo
