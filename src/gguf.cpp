#include "gguf.hpp"

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <stdexcept>

namespace nemo {

size_t ggml_type_size(uint32_t type) {
    switch (type) {
    case GGML_TYPE_F32: return 4;
    case GGML_TYPE_BF16: return 2;
    default: return 0;
    }
}

size_t ggml_blck_size(uint32_t type) {
    switch (type) {
    case GGML_TYPE_F32: case GGML_TYPE_BF16: return 1;
    case GGML_TYPE_Q8_0: return 32;
    case GGML_TYPE_Q4_K: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ4_XS: case GGML_TYPE_IQ1_M:
        return 256;
    default: return 0;
    }
}

size_t ggml_row_bytes(uint32_t type, uint64_t n_elems) {
    size_t be = ggml_blck_size(type);
    if (!be) throw std::runtime_error("unsupported ggml type " + std::to_string(type));
    if (n_elems % be) throw std::runtime_error("ggml row not a whole number of blocks");
    size_t blocks = (size_t) (n_elems / be);
    switch (type) {
    case GGML_TYPE_F32: return blocks * 4;
    case GGML_TYPE_BF16: return blocks * 2;
    case GGML_TYPE_Q8_0: return blocks * 34;
    case GGML_TYPE_Q4_K: return blocks * 144;
    case GGML_TYPE_IQ2_XXS: return blocks * 66;
    case GGML_TYPE_IQ2_XS: return blocks * 74;
    case GGML_TYPE_IQ3_XXS: return blocks * 98;
    case GGML_TYPE_IQ3_S: return blocks * 110;
    case GGML_TYPE_IQ2_S: return blocks * 82;
    case GGML_TYPE_IQ4_XS: return blocks * 136;
    case GGML_TYPE_IQ1_M: return blocks * 56;
    default: throw std::runtime_error("unsupported ggml type " + std::to_string(type));
    }
}

GgufFile::~GgufFile() {
    if (map_base && map_base != MAP_FAILED) munmap(map_base, map_size);
    if (fd >= 0) close(fd);
}

struct Cur {
    const uint8_t* p = nullptr;
    const uint8_t* end = nullptr;
    void need(size_t n) const {
        if ((size_t) (end - p) < n) throw std::runtime_error("GGUF truncated");
    }
    template <class T> T get() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    uint32_t u32() { return get<uint32_t>(); }
    uint64_t u64() { return get<uint64_t>(); }
    int32_t i32() { return get<int32_t>(); }
    float f32() { return get<float>(); }
    std::string str() {
        uint64_t n = u64();
        need((size_t) n);
        std::string s((const char*) p, (size_t) n);
        p += n;
        return s;
    }
};

static std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 2);
    static const char* hex = "0123456789abcdef";
    for (unsigned char c : s) {
        switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\b': o += "\\b"; break;
        case '\f': o += "\\f"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (c < 0x20) {
                o += "\\u00";
                o += hex[c >> 4];
                o += hex[c & 15];
            } else {
                o += (char) c;
            }
        }
    }
    return o;
}

static int64_t scalar_i64(Cur& c, uint32_t t) {
    switch (t) {
    case 0: return c.get<uint8_t>();
    case 1: return c.get<int8_t>();
    case 2: return c.get<uint16_t>();
    case 3: return c.get<int16_t>();
    case 4: return c.get<uint32_t>();
    case 5: return c.get<int32_t>();
    case 6: { float f = c.f32(); return (int64_t) f; }
    case 7: return c.get<uint8_t>() != 0;
    case 10: return (int64_t) c.u64();
    case 11: return c.get<int64_t>();
    case 12: { double d = c.get<double>(); return (int64_t) d; }
    default: throw std::runtime_error("GGUF scalar type expected");
    }
}

static double scalar_f64(Cur& c, uint32_t t) {
    switch (t) {
    case 6: return c.f32();
    case 12: return c.get<double>();
    default: return (double) scalar_i64(c, t);
    }
}

static void skip_value(Cur& c, uint32_t t);

static void skip_array(Cur& c) {
    uint32_t et = c.u32();
    uint64_t n = c.u64();
    if (et == 8) {
        for (uint64_t i = 0; i < n; ++i) { uint64_t l = c.u64(); c.need((size_t) l); c.p += l; }
        return;
    }
    if (et == 9) {
        for (uint64_t i = 0; i < n; ++i) skip_array(c);
        return;
    }
    size_t sz = 0;
    switch (et) {
    case 0: case 1: case 7: sz = 1; break;
    case 2: case 3: sz = 2; break;
    case 4: case 5: case 6: sz = 4; break;
    case 10: case 11: case 12: sz = 8; break;
    default: throw std::runtime_error("GGUF unknown array element type");
    }
    if (n > (uint64_t) (c.end - c.p) / sz) throw std::runtime_error("GGUF bad array length");
    c.p += (size_t) n * sz;
}

static void skip_value(Cur& c, uint32_t t) {
    if (t == 8) { uint64_t l = c.u64(); c.need((size_t) l); c.p += l; }
    else if (t == 9) skip_array(c);
    else scalar_f64(c, t);
}

static std::vector<int> read_int_array(Cur& c) {
    uint32_t et = c.u32();
    uint64_t n = c.u64();
    std::vector<int> v;
    v.reserve((size_t) n);
    for (uint64_t i = 0; i < n; ++i) v.push_back((int) scalar_i64(c, et));
    return v;
}

bool GgufFile::open(const std::string& path, std::string& err) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open " + path; return false; }
    struct stat st{};
    if (fstat(fd, &st) != 0) { err = "cannot stat " + path; return false; }
    map_size = (size_t) st.st_size;
    map_base = (uint8_t*) mmap(nullptr, map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map_base == MAP_FAILED) { err = "mmap failed for " + path; map_base = nullptr; return false; }

    try {
        Cur c{map_base, map_base + map_size};
        uint32_t magic = c.u32();
        if (magic != 0x46554747u) { err = "not a GGUF file"; return false; }
        uint32_t version = c.u32();
        if (version != 3) { err = "unsupported GGUF version"; return false; }
        uint64_t n_tensors = c.u64();
        uint64_t n_kv = c.u64();
        uint32_t alignment = 32;

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = c.str();
            uint32_t t = c.u32();
            auto& m = meta;
            if (key == "general.alignment") {
                alignment = (uint32_t) scalar_i64(c, t);
            } else if (key == "general.architecture") {
                m.arch = c.str();
            } else if (key == "nemochonk.block_count") {
                m.n_layers = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.context_length") {
                (void) scalar_i64(c, t);
            } else if (key == "nemochonk.embedding_length") {
                m.n_embd = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.feed_forward_length") {
                m.ffn_len = read_int_array(c);
            } else if (key == "nemochonk.attention.head_count") {
                m.n_head = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.attention.head_count_kv") {
                m.head_kv = read_int_array(c);
            } else if (key == "nemochonk.attention.layer_norm_rms_epsilon") {
                m.rms_eps = (float) scalar_f64(c, t);
            } else if (key == "nemochonk.attention.layer_norm_epsilon") {
                m.attn_eps = (float) scalar_f64(c, t);
            } else if (key == "nemochonk.attention.indexer.head_count") {
                m.idx_heads = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.attention.indexer.key_length") {
                m.idx_dim = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.attention.indexer.top_k") {
                m.idx_topk = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.expert_count") {
                m.n_experts = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.expert_used_count") {
                m.n_used = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.expert_shared_count") {
                m.n_shared = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.expert_feed_forward_length") {
                m.expert_ff_len = read_int_array(c);
            } else if (key == "nemochonk.expert_weights_scale") {
                m.expert_scale = (float) scalar_f64(c, t);
            } else if (key == "nemochonk.expert_weights_norm") {
                m.expert_norm = scalar_i64(c, t) != 0;
            } else if (key == "nemochonk.expert_gating_func") {
                m.expert_gating = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.moe_latent_size") {
                m.latent = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.router_bias_space") {
                m.router_bias_space = c.str();
            } else if (key == "nemochonk.ssm.conv_kernel") {
                m.ssm_conv = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.ssm.group_count") {
                m.ssm_groups = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.ssm.state_size") {
                m.ssm_state = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.ssm.inner_size") {
                m.ssm_inner = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.ssm.time_step_rank") {
                m.ssm_rank = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.hyper_connection.count") {
                m.hc_count = (int) scalar_i64(c, t);
            } else if (key == "nemochonk.vocab_size") {
                m.n_vocab = (int) scalar_i64(c, t);
            } else if (key == "tokenizer.ggml.bos_token_id") {
                m.bos_id = (int) scalar_i64(c, t);
            } else if (key == "tokenizer.ggml.eos_token_id") {
                m.eos_id = (int) scalar_i64(c, t);
            } else if (key == "tokenizer.ggml.padding_token_id") {
                m.pad_id = (int) scalar_i64(c, t);
            } else if (key == "tokenizer.ggml.unknown_token_id") {
                m.unk_id = (int) scalar_i64(c, t);
            } else if (key == "tokenizer.ggml.add_bos_token") {
                m.add_bos = scalar_i64(c, t) != 0;
            } else if (key == "tokenizer.ggml.add_eos_token") {
                m.add_eos = scalar_i64(c, t) != 0;
            } else if (key == "tokenizer.ggml.model") {
                m.tok_model = c.str();
            } else if (key == "tokenizer.ggml.pre") {
                m.tok_pre = c.str();
            } else if (key == "tokenizer.chat_template") {
                m.chat_template = c.str();
            } else if (key == "tokenizer.ggml.tokens") {
                uint32_t et = c.u32();
                if (et != 8) throw std::runtime_error("tokenizer.ggml.tokens is not a string array");
                uint64_t n = c.u64();
                m.n_vocab = (int) n;
                m.vocab_json.reserve((size_t) n * 12);
                m.vocab_json += '{';
                for (uint64_t j = 0; j < n; ++j) {
                    std::string s = c.str();
                    if (j) m.vocab_json += ',';
                    m.vocab_json += '"';
                    m.vocab_json += json_escape(s);
                    m.vocab_json += "\":";
                    m.vocab_json += std::to_string(j);
                }
                m.vocab_json += '}';
            } else if (key == "tokenizer.ggml.merges") {
                uint32_t et = c.u32();
                if (et != 8) throw std::runtime_error("tokenizer.ggml.merges is not a string array");
                uint64_t n = c.u64();
                m.merges_txt.reserve((size_t) n * 8);
                for (uint64_t j = 0; j < n; ++j) {
                    std::string s = c.str();
                    m.merges_txt += s;
                    m.merges_txt += '\n';
                }
            } else if (key == "tokenizer.ggml.token_type") {
                uint32_t et = c.u32();
                uint64_t n = c.u64();
                m.types_json.reserve((size_t) n * 2 + 2);
                m.types_json += '[';
                for (uint64_t j = 0; j < n; ++j) {
                    int64_t v = scalar_i64(c, et);
                    if (j) m.types_json += ',';
                    m.types_json += std::to_string(v);
                }
                m.types_json += ']';
            } else {
                skip_value(c, t);
            }
        }

        tensors.reserve((size_t) n_tensors);
        index.reserve((size_t) n_tensors * 2);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = c.str();
            uint32_t nd = c.u32();
            ti.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) ti.dims[d] = c.u64();
            ti.type = c.u32();
            ti.offset = c.u64();
            uint64_t elems = 1;
            for (uint64_t d : ti.dims) elems *= d;
            size_t be = ggml_blck_size(ti.type);
            if (!be || elems % be) throw std::runtime_error("bad tensor dims/type for " + ti.name);
            ti.bytes = ggml_row_bytes(ti.type, elems);
            index[ti.name] = tensors.size();
            tensors.push_back(std::move(ti));
        }
        uint64_t cur_off = (uint64_t) (c.p - map_base);
        data_start = (cur_off + alignment - 1) / alignment * alignment;
        for (auto& ti : tensors) {
            if (data_start + ti.offset + ti.bytes > map_size)
                throw std::runtime_error("tensor out of file bounds: " + ti.name);
            ti.data = map_base + data_start + ti.offset;
        }
    } catch (const std::exception& e) {
        err = std::string("GGUF parse: ") + e.what();
        return false;
    }

    if (meta.arch != "nemochonk") { err = "unexpected architecture: " + meta.arch; return false; }
    return true;
}

const TensorInfo* GgufFile::find(const std::string& name) const {
    auto it = index.find(name);
    return it == index.end() ? nullptr : &tensors[it->second];
}

}  // namespace nemo
