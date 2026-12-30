#include "engine.hpp"

#include "program/tokenizer/pretok_cased.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>

namespace nemo {

namespace {

void pretok_mistral5(const char* text, size_t size, std::vector<size_t>& ends) {
    basalt::program::tokenizer::pretok_cased(text, size, ends, {false, true});
}

uint32_t sample_token(const float* logits, int n_vocab, float temp, int top_k, float top_p,
                      std::mt19937& rng) {
    if (temp <= 0.f) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n_vocab; ++i)
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        return (uint32_t) best;
    }
    std::vector<int> idx((size_t) n_vocab);
    for (int i = 0; i < n_vocab; ++i) idx[(size_t) i] = i;
    auto cmp = [&](int a, int b) { return logits[a] > logits[b]; };
    if (top_k > 0 && top_k < n_vocab) {
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), cmp);
        idx.resize((size_t) top_k);
    } else {
        std::sort(idx.begin(), idx.end(), cmp);
    }
    std::vector<float> probs(idx.size());
    float maxv = logits[idx[0]];
    double sum = 0.0;
    for (size_t i = 0; i < idx.size(); ++i) {
        probs[i] = std::exp((logits[idx[i]] - maxv) / temp);
        sum += probs[i];
    }
    for (float& p : probs) p = (float) (p / sum);
    if (top_p > 0.f && top_p < 1.f) {
        float cum = 0.f;
        size_t keep = probs.size();
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= top_p) { keep = i + 1; break; }
        }
        probs.resize(keep);
    }
    std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
    return (uint32_t) idx[dist(rng)];
}

}  // namespace

bool Engine::init(const std::string& model_path, const Config& cfg, std::string& err) {
    if (!model.load(model_path, cfg, err)) return false;
    tokenizer.set_pretokenize(pretok_mistral5);
    tokenizer.set_ignore_merges(true);
    if (!tokenizer.load(model.gg.meta.vocab_json, model.gg.meta.merges_txt,
                        model.gg.meta.types_json, err)) {
        tokenizer_error = "tokenizer load failed: " + err;
        err = tokenizer_error;
        return false;
    }
    return true;
}

void Engine::clear_prompt_cache() {
    prompt_cache_valid_ = false;
    prompt_cache_tokens_.clear();
    prompt_cache_prefix_ = 0;
    model.clear_prefix_state();
}

bool Engine::generate(const std::vector<int32_t>& prompt, int max_new, int spec_drafts,
                      const SampleOptions& opt, const std::vector<int32_t>* stop_tokens,
                      std::vector<int32_t>& out_tokens, GenStats& stats, std::string& err,
                      const std::function<void(int32_t)>& on_token) {
    out_tokens.clear();
    stats = GenStats{};
    stats.prompt_tokens = (int64_t) prompt.size();
    if (prompt.empty()) { err = "empty prompt"; return false; }
    if ((int64_t) prompt.size() + 1 > model.context) {
        err = "prompt does not fit in context";
        return false;
    }
    if (max_new < 0) max_new = 0;
    const int64_t room = model.context - (int64_t) prompt.size();
    const int64_t limit = max_new > 0 ? std::min<int64_t>(max_new, room) : room;
    if (limit < 1) { err = "prompt leaves no room for generation"; return false; }

    const bool greedy = opt.greedy || opt.temperature <= 0.0f;
    std::mt19937 rng((uint32_t) opt.seed);
    const int n_vocab = model.meta().n_vocab;
    const int32_t eos_id = model.meta().eos_id;
    auto is_stop = [&](int32_t tok) {
        if (stop_tokens)
            return std::find(stop_tokens->begin(), stop_tokens->end(), tok) != stop_tokens->end();
        return tok == eos_id;
    };

    int64_t cache_start = 0;
    if (prompt_cache_valid_ && prompt_cache_prefix_ > 0 &&
        (int64_t) prompt.size() > prompt_cache_prefix_ &&
        prompt_cache_tokens_.size() >= (size_t) prompt_cache_prefix_) {
        bool match = true;
        for (int64_t i = 0; i < prompt_cache_prefix_; ++i) {
            if (prompt_cache_tokens_[(size_t) i] != prompt[(size_t) i]) { match = false; break; }
        }
        if (match) cache_start = prompt_cache_prefix_;
    }
    prompt_cache_valid_ = false;
    prompt_cache_tokens_.clear();
    prompt_cache_prefix_ = 0;

    auto t0 = std::chrono::steady_clock::now();
    if (cache_start > 0) {
        if (!model.restore_prefix_state(cache_start, err)) return false;
        if (model.has_draft()) model.drafter.reset_ring_state(cache_start);
    } else {
        model.clear_prefix_state();
        if (!model.reset_state(err)) return false;
        if (model.has_draft()) model.drafter.reset_ring_state(0);
    }

    const int64_t chunk = (int64_t) model.max_rows;
    const int64_t full_boundary = ((int64_t) prompt.size() / chunk) * chunk;
    bool prefix_captured = cache_start > 0 && cache_start == full_boundary;
    int32_t first = 0;
    for (size_t off = (size_t) cache_start; off < prompt.size(); off += (size_t) model.max_rows) {
        const int rows = (int) std::min<size_t>((size_t) model.max_rows, prompt.size() - off);
        const bool last = (off + (size_t) rows == prompt.size());
        if (last) {
            if (greedy) {
                if (!model.forward_rows_argmax(prompt.data() + off, rows, (int64_t) off, first, err))
                    return false;
            } else {
                if (!model.forward_rows(prompt.data() + off, rows, (int64_t) off, true, err))
                    return false;
                first = (int32_t) sample_token(model.logits_ptr(), n_vocab, opt.temperature,
                                               (int) opt.top_k, opt.top_p, rng);
            }
        } else if (!model.forward_rows(prompt.data() + off, rows, (int64_t) off, false, err)) {
            return false;
        }
        if (!prefix_captured && full_boundary > 0 && (int64_t) (off + (size_t) rows) == full_boundary) {
            if (!model.save_prefix_state(full_boundary, err)) return false;
            prefix_captured = true;
        }
    }
    stats.cached_tokens = cache_start;

    auto emit = [&](int32_t tok) -> bool {
        out_tokens.push_back(tok);
        ++stats.generated;
        if (on_token) on_token(tok);
        return is_stop(tok);
    };
    bool stopped = emit(first);
    auto t1 = std::chrono::steady_clock::now();
    stats.prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    int64_t pos = (int64_t) prompt.size();
    auto t2 = std::chrono::steady_clock::now();
    const bool use_draft = greedy && model.has_draft() && spec_drafts > 0 && limit > 1;
    if (!use_draft) {
        int32_t cur = first;
        while (!stopped && (int64_t) out_tokens.size() < limit && pos < model.context) {
            int32_t next = 0;
            if (greedy) {
                if (!model.forward_token_argmax(cur, pos++, next, err)) return false;
            } else {
                if (!model.forward_token(cur, pos++, err)) return false;
                next = (int32_t) sample_token(model.logits_ptr(), n_vocab, opt.temperature,
                                              (int) opt.top_k, opt.top_p, rng);
            }
            cur = next;
            ++stats.rounds;
            ++stats.decoded_rows;
            stopped = emit(cur);
        }
    } else {
        int32_t anchor = first;
        const int draft_k = std::min(spec_drafts, DraftModel::kMaxDrafts);
        while (!stopped && (int64_t) out_tokens.size() < limit && pos < model.context) {
            const int64_t P = pos;
            const int64_t rem = limit - (int64_t) out_tokens.size();
            const int k = (int) std::min<int64_t>(draft_k, std::max<int64_t>(0, rem - 1));
            int32_t drafts[8] = {};
            float conf[8] = {};
            if (k > 0) {
                if (!model.drafter.draft_block(anchor, P, k, drafts, conf, model.stream, err))
                    return false;
            }
            int32_t batch[8] = {};
            batch[0] = anchor;
            for (int i = 0; i < k; ++i) batch[i + 1] = drafts[i];
            if (!model.forward_verify(batch, 1 + k, P, err)) return false;
            int A = 0;
            while (A < k && model.verify_argmax(A) == drafts[A]) ++A;
            ++stats.rounds;
            stats.drafted += k;
            stats.accepted += A;
            stats.decoded_rows += 1 + k;
            int accepted_out = 0;
            bool stop = false;
            for (int i = 0; i < A; ++i) {
                accepted_out = i + 1;
                if (emit(drafts[i])) { stop = true; break; }
            }
            int32_t next_anchor = -1;
            if (!stop) {
                next_anchor = model.verify_argmax(A < k ? A : k);
                if (emit(next_anchor)) stop = true;
            }
            int kept = A + 1;
            if (stop && accepted_out < A) kept = (accepted_out - 1) + 2;
            if (kept > 1 + k) kept = 1 + k;
            if (!model.settle_verify(kept, P, err)) return false;
            pos = P + kept;
            if (stop) { stopped = true; break; }
            anchor = next_anchor;
        }
    }
    auto t3 = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    cudaError_t ce = cudaStreamSynchronize(model.stream);
    if (ce != cudaSuccess) {
        err = std::string("CUDA sync: ") + cudaGetErrorString(ce);
        return false;
    }
    ce = cudaStreamSynchronize(model.copy_stream);
    if (ce != cudaSuccess) {
        err = std::string("CUDA copy sync: ") + cudaGetErrorString(ce);
        return false;
    }
    if (prefix_captured && full_boundary > 0) {
        prompt_cache_tokens_ = prompt;
        prompt_cache_prefix_ = full_boundary;
        prompt_cache_valid_ = true;
    }
    return true;
}

}  // namespace nemo
