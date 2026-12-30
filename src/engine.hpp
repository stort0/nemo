// Request-level generation wrapper around Model + Tokenizer, shared by the
// interactive chat CLI and the OpenAI-compatible HTTP server.
#pragma once

#include "model.hpp"

#include "basalt/program/tokenizer.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace nemo {

struct SampleOptions {
    bool greedy = true;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float top_k = 0.0f;
    uint64_t seed = 0;
};

struct GenStats {
    int64_t prompt_tokens = 0;
    int64_t generated = 0;
    int64_t rounds = 0;
    int64_t drafted = 0;
    int64_t accepted = 0;
    int64_t decoded_rows = 0;
    int64_t cached_tokens = 0;
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
};

class Engine {
public:
    Model model;
    basalt::program::Tokenizer tokenizer;
    std::string tokenizer_error;

    int64_t context() const { return model.context; }

    bool init(const std::string& model_path, const Config& cfg, std::string& err);

    // Drop the in-memory prompt prefix cache (the next generate fully prefills its prompt).
    void clear_prompt_cache();

    // Generates at most max_new tokens (0 = bounded only by context and stop
    // tokens). Stop-token ids are emitted in out_tokens/on_token and end the
    // request. Greedy requests use DFlash2 speculation when spec_drafts > 0 and
    // the drafter is loaded; sampling requests always decode without drafting.
    bool generate(const std::vector<int32_t>& prompt, int max_new, int spec_drafts,
                  const SampleOptions& opt, const std::vector<int32_t>* stop_tokens,
                  std::vector<int32_t>& out_tokens, GenStats& stats, std::string& err,
                  const std::function<void(int32_t)>& on_token = {});

private:
    // Prefix cache for the single live state. The token list is the last prompt whose state snapshot was saved;
    // generated decode tokens are not cached. Only chunk-aligned prompt prefixes are reused.
    bool prompt_cache_valid_ = false;
    std::vector<int32_t> prompt_cache_tokens_;
    int64_t prompt_cache_prefix_ = 0;
};

}  // namespace nemo
