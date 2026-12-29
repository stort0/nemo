#include "model.hpp"

#include "basalt/program/tokenizer.hpp"
#include "program/tokenizer/pretok_cased.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

void pretok_mistral5(const char* text, size_t size, std::vector<size_t>& ends) {
    basalt::program::tokenizer::pretok_cased(text, size, ends, {false, true});
}

uint32_t sample_token(const float* logits, int n_vocab, float temp, int top_k, float top_p, std::mt19937& rng) {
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

struct ChatMessage {
    std::string role;
    std::string content;
};

// Text-only rendering of the model's chat template (tokenizer.chat_template).
std::string render_chat_text(const std::vector<ChatMessage>& messages, const std::string& effort) {
    std::string out = "<s>";
    bool first_user = true;
    bool has_text = false;
    auto append_content = [&](const std::string& content) {
        if (content.empty()) return;
        if (has_text) out += "\n\n";
        out += content;
        has_text = true;
    };
    for (size_t i = 0; i < messages.size(); ++i) {
        const ChatMessage& m = messages[i];
        const bool first = (i == 0 || messages[i - 1].role != m.role);
        const bool last = (i + 1 == messages.size() || messages[i + 1].role != m.role);
        if (first || m.role == "system") has_text = false;
        if (m.role == "system") {
            out += "[SYSTEM_PROMPT]";
            append_content(m.content);
            out += "[/SYSTEM_PROMPT]";
        } else if (m.role == "user") {
            if (first_user) {
                first_user = false;
                out += "[MODEL_SETTINGS]{\"reasoning_effort\": \"";
                out += effort;
                out += "\"}[/MODEL_SETTINGS]";
            }
            if (first) out += "[INST]";
            append_content(m.content);
            if (last) out += "[/INST]";
        } else if (m.role == "assistant") {
            append_content(m.content);
            if (last) out += "</s>";
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    nemo::Config cfg;
    int max_new = 16;
    std::string prompt_text;
    std::string tokens_arg;
    float temp = 0.f, top_p = 1.f;
    int top_k = 0;
    uint32_t seed = 0;
    bool no_bos = false;
    bool debug = false;
    bool show_tokens = false;
    bool chat_mode = false;
    bool max_new_set = false;
    bool show_thinking = false;
    std::string system_prompt;
    std::string reasoning_effort = "high";
    std::string draft_dir;
    int draft_k = 3;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "-m" || a == "--model") model_path = next();
        else if (a == "-p" || a == "--prompt") prompt_text = next();
        else if (a == "--tokens") tokens_arg = next();
        else if (a == "-n" || a == "--predict" || a == "--max-tokens") { max_new = std::stoi(next()); max_new_set = true; }
        else if (a == "--ctx") cfg.context = std::stoll(next());
        else if (a == "--ram-gb") cfg.ram_budget = (size_t) (std::stod(next()) * (1ull << 30));
        else if (a == "--vram-gb") cfg.vram_budget = (size_t) (std::stod(next()) * (1ull << 30));
        else if (a == "--temp") temp = std::stof(next());
        else if (a == "--top-p") top_p = std::stof(next());
        else if (a == "--top-k") top_k = std::stoi(next());
        else if (a == "--seed") seed = (uint32_t) std::stoul(next());
        else if (a == "--no-bos") no_bos = true;
        else if (a == "--debug") debug = true;
        else if (a == "--show-tokens") show_tokens = true;
        else if (a == "--chat") chat_mode = true;
        else if (a == "--system") { system_prompt = next(); chat_mode = true; }
        else if (a == "--reasoning-effort") reasoning_effort = next();
        else if (a == "--show-thinking") show_thinking = true;
        else if (a == "--draft") draft_dir = next();
        else if (a == "--draft-k") draft_k = std::stoi(next());
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (model_path.empty()) {
        std::fprintf(stderr,
                     "usage: nemo -m model.gguf [-p text | --tokens a,b,c] [-n N] [--chat [--system TEXT]]\n");
        return 2;
    }
    if (reasoning_effort != "low" && reasoning_effort != "high" && reasoning_effort != "max") {
        std::fprintf(stderr, "reasoning-effort must be low, high or max\n");
        return 2;
    }
    if (draft_k < 1 || draft_k > nemo::DraftModel::kMaxDrafts) {
        std::fprintf(stderr, "--draft-k must be 1..%d\n", nemo::DraftModel::kMaxDrafts);
        return 2;
    }
    if (cfg.context <= 0) cfg.context = 8192;
    if (!max_new_set && chat_mode) max_new = 512;
    if (max_new < 0) max_new = 0;
    if (!draft_dir.empty()) {
        if (temp > 0.f) {
            std::fprintf(stderr, "nemo: speculative decoding disabled for sampling (temp > 0)\n");
        } else {
            cfg.draft_dir = draft_dir;
        }
    }

    nemo::Model model;
    std::string err;
    auto t_load0 = std::chrono::steady_clock::now();
    if (!model.load(model_path, cfg, err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    auto t_load1 = std::chrono::steady_clock::now();

    basalt::program::Tokenizer tok;
    tok.set_pretokenize(pretok_mistral5);
    tok.set_ignore_merges(true);
    if (!tok.load(model.gg.meta.vocab_json, model.gg.meta.merges_txt, model.gg.meta.types_json, err)) {
        std::fprintf(stderr, "tokenizer load failed: %s\n", err.c_str());
        return 1;
    }

    std::mt19937 rng(seed);
    const int32_t eos_id = model.gg.meta.eos_id;
    const int n_vocab = model.gg.meta.n_vocab;

    auto print_debug_top = [&](int step) {
        if (!debug) return;
        const float* lg = model.logits_ptr();
        std::vector<int> top((size_t) n_vocab);
        for (int i = 0; i < n_vocab; ++i) top[(size_t) i] = i;
        std::partial_sort(top.begin(), top.begin() + 5, top.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        std::fprintf(stderr, "step %d top:", step);
        for (int j = 0; j < 5; ++j) std::fprintf(stderr, " %d=%.4f", top[j], lg[top[j]]);
        int nan = 0;
        for (int i = 0; i < n_vocab; ++i) if (!std::isfinite(lg[i])) ++nan;
        std::fprintf(stderr, " nonfinite=%d\n", nan);
    };

    auto forward_prompt_chunks = [&](const int32_t* tokens, size_t count, int64_t pos0,
                                     bool want_logits) -> bool {
        for (size_t off = 0; off < count; off += (size_t) nemo::Model::kMaxRows) {
            const int rows = (int) std::min((size_t) nemo::Model::kMaxRows, count - off);
            const bool last = (off + (size_t) rows == count);
            if (!model.forward_rows(tokens + off, rows, pos0 + (int64_t) off, want_logits && last, err)) {
                std::fprintf(stderr, "forward failed at pos %lld: %s\n", (long long) (pos0 + off), err.c_str());
                return false;
            }
        }
        return true;
    };

    auto forward_prompt_chunks_argmax = [&](const int32_t* tokens, size_t count, int64_t pos0,
                                            int32_t& next) -> bool {
        for (size_t off = 0; off < count; off += (size_t) nemo::Model::kMaxRows) {
            const int rows = (int) std::min((size_t) nemo::Model::kMaxRows, count - off);
            const bool last = (off + (size_t) rows == count);
            if (last) {
                if (!model.forward_rows_argmax(tokens + off, rows, pos0 + (int64_t) off, next, err)) {
                    std::fprintf(stderr, "forward failed at pos %lld: %s\n", (long long) (pos0 + off), err.c_str());
                    return false;
                }
            } else {
                if (!model.forward_rows(tokens + off, rows, pos0 + (int64_t) off, false, err)) {
                    std::fprintf(stderr, "forward failed at pos %lld: %s\n", (long long) (pos0 + off), err.c_str());
                    return false;
                }
            }
        }
        return true;
    };

    if (!chat_mode) {
        if (!tokens_arg.empty() && !prompt_text.empty()) {
            std::fprintf(stderr, "use either --tokens or -p, not both\n");
            return 2;
        }
        std::vector<int32_t> prompt;
        if (!tokens_arg.empty()) {
            size_t i = 0;
            while (i < tokens_arg.size()) {
                size_t j = tokens_arg.find(',', i);
                if (j == std::string::npos) j = tokens_arg.size();
                if (j > i) prompt.push_back(std::stoi(tokens_arg.substr(i, j - i)));
                i = j + 1;
            }
        } else {
            if (model.gg.meta.add_bos && !no_bos) prompt.push_back(model.gg.meta.bos_id);
            if (!prompt_text.empty()) {
                std::vector<int32_t> ids;
                if (!tok.encode(prompt_text, true, {}, {}, ids, err)) {
                    std::fprintf(stderr, "tokenize failed: %s\n", err.c_str());
                    return 1;
                }
                prompt.insert(prompt.end(), ids.begin(), ids.end());
            }
        }
        if (prompt.empty()) {
            std::fprintf(stderr, "empty prompt\n");
            return 2;
        }
        if ((int64_t) prompt.size() + max_new > model.context) {
            std::fprintf(stderr, "prompt + generation exceeds context\n");
            return 2;
        }
        if (show_tokens) {
            std::fprintf(stderr, "prompt tokens:");
            for (size_t i = 0; i < prompt.size(); ++i) std::fprintf(stderr, " %d", prompt[i]);
            std::fprintf(stderr, "\n");
        }
        const bool fast_greedy = temp <= 0.f && !debug;
        auto t_gen0 = std::chrono::steady_clock::now();
        if (!model.reset_state(err)) { std::fprintf(stderr, "reset failed: %s\n", err.c_str()); return 1; }
        int32_t first_token = 0;
        if (fast_greedy) {
            if (!forward_prompt_chunks_argmax(prompt.data(), prompt.size(), 0, first_token)) return 1;
        } else if (!forward_prompt_chunks(prompt.data(), prompt.size(), 0, true)) return 1;
        int64_t pos = (int64_t) prompt.size();
        int n_gen = 0;
        int64_t spec_rounds = 0, spec_req = 0, spec_acc = 0;
        if (!model.has_draft()) {
            int32_t cur = fast_greedy ? first_token : 0;
            for (int step = 0; step < max_new; ++step) {
                uint32_t picked;
                if (fast_greedy) {
                    picked = (uint32_t) cur;
                } else {
                    print_debug_top(step);
                    picked = sample_token(model.logits_ptr(), n_vocab, temp, top_k, top_p, rng);
                }
                if (!tokens_arg.empty()) {
                    std::printf("%u\n", picked);
                } else {
                    const std::string& bytes = tok.token_bytes((int32_t) picked);
                    std::fwrite(bytes.data(), 1, bytes.size(), stdout);
                    std::fflush(stdout);
                }
                ++n_gen;
                if ((int32_t) picked == eos_id) break;
                if (step + 1 < max_new) {
                    if (fast_greedy) {
                        int32_t next = 0;
                        if (!model.forward_token_argmax((int32_t) picked, pos++, next, err)) {
                            std::fprintf(stderr, "forward failed at step %d: %s\n", step, err.c_str());
                            return 1;
                        }
                        cur = next;
                    } else if (!model.forward_token((int32_t) picked, pos++, err)) {
                        std::fprintf(stderr, "forward failed at step %d: %s\n", step, err.c_str());
                        return 1;
                    }
                }
            }
        } else if (max_new > 0) {
            auto emit = [&](int32_t token) -> bool {
                if (!tokens_arg.empty()) std::printf("%u\n", token);
                else {
                    const std::string& bytes = tok.token_bytes(token);
                    std::fwrite(bytes.data(), 1, bytes.size(), stdout);
                    std::fflush(stdout);
                }
                ++n_gen;
                return token == eos_id;
            };
            if (!fast_greedy) print_debug_top(0);
            int32_t anchor = fast_greedy ? first_token
                                         : (int32_t) sample_token(model.logits_ptr(), n_vocab, 0.f, 0, 1.f, rng);
            bool stopped = emit(anchor);
            while (!stopped && n_gen < max_new) {
                const int64_t P = pos;
                const int64_t rem = max_new - n_gen;
                const int k = (int) std::min<int64_t>(draft_k, std::max<int64_t>(0, rem - 1));
                int32_t drafts[8] = {};
                float conf[8] = {};
                if (k > 0) {
                    if (!model.drafter.draft_block(anchor, P, k, drafts, conf, model.stream, err)) {
                        std::fprintf(stderr, "draft failed at pos %lld: %s\n", (long long) P, err.c_str());
                        return 1;
                    }
                }
                int32_t batch[8] = {};
                batch[0] = anchor;
                for (int i = 0; i < k; ++i) batch[i + 1] = drafts[i];
                if (!model.forward_verify(batch, 1 + k, P, err)) {
                    std::fprintf(stderr, "verify forward failed at pos %lld: %s\n", (long long) P, err.c_str());
                    return 1;
                }
                int A = 0;
                while (A < k && model.verify_argmax(A) == drafts[A]) ++A;
                if (debug) {
                    std::fprintf(stderr, "spec P=%lld anchor=%d k=%d drafts:", (long long) P, anchor, k);
                    for (int i = 0; i < k; ++i) std::fprintf(stderr, " %d/%d", drafts[i], model.verify_argmax(i));
                    std::fprintf(stderr, " A=%d nextA=%d\n", A, model.verify_argmax(A < k ? A : k));
                }
                ++spec_rounds;
                spec_req += k;
                spec_acc += A;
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
                if (!model.settle_verify(kept, P, err)) {
                    std::fprintf(stderr, "settle failed at pos %lld: %s\n", (long long) P, err.c_str());
                    return 1;
                }
                pos = P + kept;
                if (stop) break;
                anchor = next_anchor;
            }
        }
        if (tokens_arg.empty()) std::printf("\n");
        auto t_gen1 = std::chrono::steady_clock::now();
        double load_s = std::chrono::duration<double>(t_load1 - t_load0).count();
        double gen_s = std::chrono::duration<double>(t_gen1 - t_gen0).count();
        const int64_t produced = (int64_t) prompt.size() + n_gen;
        std::fprintf(stderr, "nemo: load %.2fs, %lld prompt tokens, %d generated in %.2fs (%.2f tok/s)\n",
                     load_s, (long long) prompt.size(), n_gen, gen_s,
                     gen_s > 0 ? (double) (produced - 1) / gen_s : 0.0);
        if (spec_rounds > 0)
            std::fprintf(stderr, "nemo: draft %lld rounds, %.2f of %.2f drafts accepted/round (%.2f tok/round)\n",
                         (long long) spec_rounds, spec_rounds ? (double) spec_acc / spec_rounds : 0.0,
                         spec_rounds ? (double) spec_req / spec_rounds : 0.0,
                         spec_rounds ? (double) (spec_acc + spec_rounds) / spec_rounds : 0.0);
        return 0;
    }

    // ---- Chat mode (one-shot with -p, or interactive on stdin) ----
    std::vector<ChatMessage> history;
    if (!system_prompt.empty()) history.push_back({"system", system_prompt});
    std::vector<int32_t> consumed;
    bool state_valid = false;

    auto reset_chat_state = [&]() -> bool {
        if (!model.reset_state(err)) {
            std::fprintf(stderr, "reset failed: %s\n", err.c_str());
            return false;
        }
        consumed.clear();
        state_valid = false;
        return true;
    };

    auto run_chat_turn = [&](const std::string& user_text, bool print_newline) -> bool {
        history.push_back({"user", user_text});
        std::vector<int32_t> full;
        std::string rendered;
        for (;;) {
            rendered = render_chat_text(history, reasoning_effort);
            full.clear();
            if (!tok.encode(rendered, true, {}, {}, full, err)) {
                std::fprintf(stderr, "tokenize failed: %s\n", err.c_str());
                return false;
            }
            if ((int64_t) full.size() + max_new + 2 <= model.context) break;
            size_t drop = 0;
            while (drop < history.size() && history[drop].role == "system") ++drop;
            if (drop >= history.size()) {
                std::fprintf(stderr, "system prompt + generation exceeds context\n");
                return false;
            }
            history.erase(history.begin() + (ptrdiff_t) drop);
        }
        if (show_tokens) {
            std::fprintf(stderr, "prompt tokens:");
            for (int32_t id : full) std::fprintf(stderr, " %d", id);
            std::fprintf(stderr, "\n");
        }

        const bool fast_greedy = temp <= 0.f && !debug;
        int32_t first_token = 0;
        bool prefix = state_valid && full.size() >= consumed.size() &&
                      std::equal(consumed.begin(), consumed.end(), full.begin());
        if (prefix && full.size() == consumed.size()) prefix = false;  // need fresh logits
        if (!prefix) {
            if (!reset_chat_state()) return false;
            state_valid = true;
            if (fast_greedy) {
                if (!forward_prompt_chunks_argmax(full.data(), full.size(), 0, first_token)) return false;
            } else if (!forward_prompt_chunks(full.data(), full.size(), 0, true)) return false;
            consumed = full;
        } else {
            const size_t base = consumed.size();
            if (fast_greedy) {
                if (!forward_prompt_chunks_argmax(full.data() + base, full.size() - base, (int64_t) base, first_token))
                    return false;
            } else if (!forward_prompt_chunks(full.data() + base, full.size() - base, (int64_t) base, true)) return false;
            consumed.insert(consumed.end(), full.begin() + (ptrdiff_t) base, full.end());
        }

        int32_t think_start = -1, think_end = -1;
        {
            std::vector<int32_t> t;
            if (tok.encode("[THINK]", true, {}, {}, t, err) && t.size() == 1) think_start = t[0];
            t.clear();
            if (tok.encode("[/THINK]", true, {}, {}, t, err) && t.size() == 1) think_end = t[0];
        }
        std::vector<int32_t> generated;
        std::string reply;
        bool in_think = false;
        auto emit_chat = [&](int32_t token) -> bool {
            if (token == eos_id) return true;
            generated.push_back(token);
            const std::string& bytes = tok.token_bytes(token);
            reply += bytes;
            if (token == think_start) {
                in_think = true;
                if (show_thinking) { std::fwrite(bytes.data(), 1, bytes.size(), stdout); std::fflush(stdout); }
            } else if (token == think_end) {
                in_think = false;
                if (show_thinking) { std::fwrite(bytes.data(), 1, bytes.size(), stdout); std::fflush(stdout); }
            } else if (!in_think || show_thinking) {
                std::fwrite(bytes.data(), 1, bytes.size(), stdout);
                std::fflush(stdout);
            }
            return false;
        };
        bool stopped = false;
        int64_t spec_rounds = 0, spec_req = 0, spec_acc = 0;
        if (!model.has_draft()) {
            int32_t cur = fast_greedy ? first_token : 0;
            for (int step = 0; step < max_new; ++step) {
                uint32_t picked;
                if (fast_greedy) {
                    picked = (uint32_t) cur;
                } else {
                    print_debug_top(step);
                    picked = sample_token(model.logits_ptr(), n_vocab, temp, top_k, top_p, rng);
                }
                if (emit_chat((int32_t) picked)) { stopped = true; break; }
                if (step + 1 >= max_new) break;
                if (fast_greedy) {
                    int32_t next = 0;
                    if (!model.forward_token_argmax((int32_t) picked, model.pos, next, err)) {
                        std::fprintf(stderr, "forward failed at step %d: %s\n", step, err.c_str());
                        return false;
                    }
                    cur = next;
                } else if (!model.forward_token((int32_t) picked, model.pos, err)) {
                    std::fprintf(stderr, "forward failed at step %d: %s\n", step, err.c_str());
                    return false;
                }
            }
            (void) stopped;
        } else if (max_new > 0) {
            if (!fast_greedy) print_debug_top(0);
            int32_t anchor = fast_greedy ? first_token
                                         : (int32_t) sample_token(model.logits_ptr(), n_vocab, 0.f, 0, 1.f, rng);
            stopped = emit_chat(anchor);
            while (!stopped && (int) generated.size() < max_new) {
                const int64_t P = model.pos;
                const int rem = max_new - (int) generated.size();
                const int k = std::min(draft_k, std::max(0, rem - 1));
                int32_t drafts[8] = {};
                float conf[8] = {};
                if (k > 0) {
                    if (!model.drafter.draft_block(anchor, P, k, drafts, conf, model.stream, err)) {
                        std::fprintf(stderr, "draft failed at pos %lld: %s\n", (long long) P, err.c_str());
                        return false;
                    }
                }
                int32_t batch[8] = {};
                batch[0] = anchor;
                for (int i = 0; i < k; ++i) batch[i + 1] = drafts[i];
                if (!model.forward_verify(batch, 1 + k, P, err)) {
                    std::fprintf(stderr, "verify forward failed at pos %lld: %s\n", (long long) P, err.c_str());
                    return false;
                }
                int A = 0;
                while (A < k && model.verify_argmax(A) == drafts[A]) ++A;
                ++spec_rounds;
                spec_req += k;
                spec_acc += A;
                int emitted = 0;
                for (int i = 0; i < A; ++i) {
                    if (emit_chat(drafts[i])) { stopped = true; break; }
                    ++emitted;
                }
                int32_t next_anchor = -1;
                if (!stopped) {
                    next_anchor = model.verify_argmax(A < k ? A : k);
                    if (emit_chat(next_anchor)) stopped = true;
                }
                int kept = 1 + emitted;
                if (kept > 1 + k) kept = 1 + k;
                if (!model.settle_verify(kept, P, err)) {
                    std::fprintf(stderr, "settle failed at pos %lld: %s\n", (long long) P, err.c_str());
                    return false;
                }
                if (stopped) break;
                anchor = next_anchor;
            }
        }
        // Keep the target model's state aligned with the rendered conversation:
        // all generated tokens, then the assistant's end-of-turn token.
        const int64_t want = (int64_t) full.size() + (int64_t) generated.size();
        while (model.pos < want) {
            const size_t idx = (size_t) (model.pos - (int64_t) full.size());
            const int32_t tok = generated[idx];
            if (!model.forward_rows(&tok, 1, model.pos, false, err)) {
                std::fprintf(stderr, "forward failed after generation: %s\n", err.c_str());
                return false;
            }
        }
        if (!model.forward_rows(&eos_id, 1, model.pos, false, err)) {
            std::fprintf(stderr, "forward failed at EOS: %s\n", err.c_str());
            return false;
        }
        consumed = full;
        consumed.insert(consumed.end(), generated.begin(), generated.end());
        consumed.push_back(eos_id);
        if (spec_rounds > 0)
            std::fprintf(stderr, "nemo: draft %lld rounds, %.2f of %.2f drafts accepted/round (%.2f tok/round)\n",
                         (long long) spec_rounds, spec_rounds ? (double) spec_acc / spec_rounds : 0.0,
                         spec_rounds ? (double) spec_req / spec_rounds : 0.0,
                         spec_rounds ? (double) (spec_acc + spec_rounds) / spec_rounds : 0.0);
        history.push_back({"assistant", reply});
        if (print_newline) {
            std::printf("\n");
            std::fflush(stdout);
        }
        return true;
    };

    if (!prompt_text.empty()) {
        if (!reset_chat_state()) return 1;
        if (!run_chat_turn(prompt_text, true)) return 1;
    } else {
        if (!reset_chat_state()) return 1;
        std::string line;
        for (;;) {
            std::printf("> ");
            std::fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "/exit" || line == "/quit") break;
            if (line == "/clear") {
                history.clear();
                if (!system_prompt.empty()) history.push_back({"system", system_prompt});
                if (!reset_chat_state()) return 1;
                continue;
            }
            if (line.rfind("/system", 0) == 0) {
                std::string s = line.size() > 7 ? line.substr(8) : std::string();
                history.clear();
                system_prompt = s;
                if (!system_prompt.empty()) history.push_back({"system", system_prompt});
                if (!reset_chat_state()) return 1;
                continue;
            }
            if (!run_chat_turn(line, true)) return 1;
        }
    }
    (void)rng;
    return 0;
}
