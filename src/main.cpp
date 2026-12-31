#include "engine.hpp"
#include "chat.hpp"
#include "server.hpp"

#include "basalt/program/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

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

int run_chat_mode(nemo::Engine& eng, int max_new, int spec_drafts, const nemo::SampleOptions& opt,
                  const std::string& reasoning_effort, const std::string& initial_system,
                  bool show_reasoning, bool show_tokens, const std::string& one_shot,
                  std::string& err) {
    const int32_t eos_id = eng.model.meta().eos_id;
    const std::vector<int32_t> stop_ids = {eos_id};
    std::vector<nemo::ChatMessage> history;
    auto make_msg = [](const char* role, const std::string& content) {
        nemo::ChatMessage m;
        m.role = role;
        m.content = content;
        return m;
    };
    std::string system_text = initial_system;
    if (!system_text.empty()) history.push_back(make_msg("system", system_text));
    std::vector<nemo::ChatToolDef> tools;

    auto print_stats = [](const nemo::GenStats& st) {
        const double dec_tok = (double) std::max<int64_t>(0, st.generated - 1);
        const double tps = st.decode_ms > 0 ? dec_tok / (st.decode_ms / 1000.0) : 0.0;
        std::fprintf(stderr,
                     "[nemo] prompt=%lld tok in %.1f ms (%.1f t/s) | gen=%lld tok in %.1f ms (%.1f t/s) | "
                     "rounds=%lld drafted=%lld accepted=%lld (%.1f%%) cached=%lld\n",
                     (long long) st.prompt_tokens, st.prompt_ms,
                     st.prompt_ms > 0 ? st.prompt_tokens / (st.prompt_ms / 1000.0) : 0.0,
                     (long long) st.generated, st.decode_ms, tps,
                     (long long) st.rounds, (long long) st.drafted, (long long) st.accepted,
                     st.drafted ? 100.0 * (double) st.accepted / (double) st.drafted : 0.0,
                     (long long) st.cached_tokens);
    };

    auto run_turn = [&](const std::string& user_text, bool print_newline) -> bool {
        history.push_back(make_msg("user", user_text));
        std::vector<int32_t> prompt_tokens;
        std::vector<nemo::ChatMessage> used;
        if (!nemo::build_chat_tokens(eng.tokenizer, history, reasoning_effort, eng.context(), max_new,
                                     prompt_tokens, &used, err, tools)) {
            std::fprintf(stderr, "[nemo] %s\n", err.c_str());
            history.pop_back();
            return false;
        }
        if (show_tokens) {
            std::fprintf(stderr, "prompt tokens:");
            for (int32_t id : prompt_tokens) std::fprintf(stderr, " %d", id);
            std::fprintf(stderr, "\n");
        }
        std::vector<int32_t> out;
        nemo::GenStats st;
        nemo::ChatStreamParser parser(tools, true);
        const bool ansi = isatty(fileno(stdout)) != 0;
        bool reasoning_open = false;
        bool reasoning_printed = false;
        auto begin_reasoning = [&] {
            if (reasoning_open) return;
            if (ansi) std::fputs("\x1b[2m", stdout);
            std::fputs("[thinking]\n", stdout);
            reasoning_open = true;
            reasoning_printed = true;
        };
        auto end_reasoning = [&] {
            if (!reasoning_open) return;
            if (ansi) std::fputs("\x1b[0m", stdout);
            std::fputs("\n[/thinking]\n\n", stdout);
            reasoning_open = false;
            std::fflush(stdout);
        };
        auto emit_reasoning = [&](const std::string& r) {
            if (!show_reasoning || r.empty()) return;
            begin_reasoning();
            std::fwrite(r.data(), 1, r.size(), stdout);
            std::fflush(stdout);
        };
        auto emit_content = [&](const std::string& c) {
            if (c.empty()) return;
            end_reasoning();
            std::fwrite(c.data(), 1, c.size(), stdout);
            std::fflush(stdout);
        };
        auto on_token = [&](int32_t id) {
            if (id == eos_id) return;
            nemo::ChatDelta d;
            parser.feed(eng.tokenizer, id, d);
            if (!d.reasoning.empty()) emit_reasoning(d.reasoning);
            if (!d.content.empty()) emit_content(d.content);
        };
        if (!eng.generate(prompt_tokens, max_new, spec_drafts, opt, &stop_ids, out, st, err, on_token)) {
            end_reasoning();
            std::fprintf(stderr, "[nemo] generate failed: %s\n", err.c_str());
            history.pop_back();
            return false;
        }
        nemo::ChatDelta tail;
        parser.finish(tail);
        if (!tail.reasoning.empty()) emit_reasoning(tail.reasoning);
        if (!tail.content.empty()) emit_content(tail.content);
        std::string content = parser.content();
        std::string reasoning = parser.reasoning();
        std::vector<nemo::ChatToolCall> calls = parser.tool_calls();
        if (content.empty() && !reasoning.empty()) {
            content = reasoning;
            reasoning.clear();
            if (!show_reasoning || !reasoning_printed) emit_content(content);
        }
        end_reasoning();
        for (const auto& c : calls) {
            std::printf("[tool_call] %s %s\n", c.name.c_str(), c.arguments.c_str());
        }
        if (print_newline) {
            std::fputc('\n', stdout);
            std::fflush(stdout);
        }
        print_stats(st);
        history = std::move(used);
        nemo::ChatMessage am;
        am.role = "assistant";
        am.content = content;
        am.reasoning = reasoning;
        am.tool_calls = std::move(calls);
        history.push_back(std::move(am));
        return true;
    };

    if (!one_shot.empty()) return run_turn(one_shot, true) ? 0 : 1;

    const std::string max_desc = max_new > 0 ? std::to_string(max_new) : std::string("uncapped");
    std::fprintf(stderr,
                 "[nemo] chat mode (ctx=%lld, spec=%d, max-tokens=%s) — /exit to quit, /reset to clear history\n",
                 (long long) eng.context(), spec_drafts, max_desc.c_str());
    std::string line;
    for (;;) {
        std::fputs("> ", stdout);
        std::fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line == "/exit" || line == "/quit") break;
        if (line == "/help") {
            std::fprintf(stderr, "chat commands: /exit, /quit, /reset, /clear, /system TEXT, /help\n");
            continue;
        }
        if (line == "/reset" || line == "/clear") {
            history.clear();
            if (!system_text.empty()) history.push_back(make_msg("system", system_text));
            std::fprintf(stderr, "[nemo] history cleared\n");
            continue;
        }
        if (line.rfind("/system", 0) == 0) {
            system_text = line.size() > 7 ? line.substr(8) : std::string();
            history.clear();
            if (!system_text.empty()) history.push_back(make_msg("system", system_text));
            continue;
        }
        if (!run_turn(line, true)) continue;
    }
    return 0;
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
    bool chat_flag = false;
    bool serve = false;
    bool max_new_set = false;
    bool show_thinking = false;
    std::string system_prompt;
    std::string reasoning_effort = "high";
    std::string draft_dir;
    int draft_k = 7;
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_id = "nemochonk-nano-95b-a7b";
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
        else if (a == "--prompt-stream") cfg.prompt_stream = std::stoi(next());
        else if (a == "--prompt-chunk") cfg.prompt_chunk = std::stoi(next());
        else if (a == "--ram-gb") cfg.ram_budget = (size_t) (std::stod(next()) * (1ull << 30));
        else if (a == "--vram-gb") cfg.vram_budget = (size_t) (std::stod(next()) * (1ull << 30));
        else if (a == "--temp") temp = std::stof(next());
        else if (a == "--top-p") top_p = std::stof(next());
        else if (a == "--top-k") top_k = std::stoi(next());
        else if (a == "--seed") seed = (uint32_t) std::stoul(next());
        else if (a == "--no-bos") no_bos = true;
        else if (a == "--debug") debug = true;
        else if (a == "--show-tokens") show_tokens = true;
        else if (a == "--chat") { chat_mode = true; chat_flag = true; }
        else if (a == "--system") { system_prompt = next(); chat_mode = true; }
        else if (a == "--reasoning-effort") reasoning_effort = next();
        else if (a == "--show-thinking") show_thinking = true;
        else if (a == "--hide-reasoning") show_thinking = false;
        else if (a == "--draft") draft_dir = next();
        else if (a == "--draft-k") draft_k = std::stoi(next());
        else if (a == "--serve") serve = true;
        else if (a == "--host") host = next();
        else if (a == "--port") port = std::stoi(next());
        else if (a == "--served-model-name" || a == "--model-name") model_id = next();
        else if (a == "--help" || a == "-h") {
            std::fprintf(stderr,
                "usage: nemo -m model.gguf [options]\n"
                "  (default)              interactive chat (or raw completion with -p/--tokens)\n"
                "  --serve                OpenAI-compatible HTTP server (/v1/models, /v1/chat/completions, /v1/completions)\n"
                "  -p, --prompt TEXT      raw completion unless --chat is given\n"
                "  --tokens A,B,C         raw completion from token ids\n"
                "  -n, --max-tokens N     max generated tokens (raw default 16, chat 512, server uncapped)\n"
                "  --ctx N                context length (default 8192)\n"
                "  --prompt-chunk N       prompt chunk rows (default 128, max 320)\n"
                "  --prompt-stream N      rows per long prompt chunk, RAM experts streamed to the GPU (default 4096, 0 off)\n"
                "  --chat                 chat mode (interactive, or one-shot with -p)\n"
                "  --system TEXT          default system prompt for chat\n"
                "  --reasoning-effort E   low | high (default) | max (also accepts medium/xhigh)\n"
                "  --show-thinking        print [THINK] reasoning in chat\n"
                "  --draft DIR --draft-k K   DFlash2 speculative decoding (greedy only)\n"
                "  --host ADDR --port N --served-model-name ID   server options\n"
                "  --ram-gb N --vram-gb N --temp T --top-p P --top-k K --seed S\n"
                "  --no-bos --debug --show-tokens\n");
            return 0;
        }
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (model_path.empty()) {
        std::fprintf(stderr,
                     "usage: nemo -m model.gguf [--chat | -p TEXT | --tokens A,B,C | --serve] [options]\n");
        return 2;
    }
    {
        const std::string norm = nemo::normalize_reasoning_effort(reasoning_effort);
        if (norm.empty()) {
            std::fprintf(stderr, "reasoning-effort must be low, high or max\n");
            return 2;
        }
        reasoning_effort = norm;
    }
    if (draft_k < 1 || draft_k > nemo::DraftModel::kMaxDrafts) {
        std::fprintf(stderr, "--draft-k must be 1..%d\n", nemo::DraftModel::kMaxDrafts);
        return 2;
    }
    if (port <= 0 || port > 65535) { std::fprintf(stderr, "invalid --port %d\n", port); return 2; }
    if (cfg.context <= 0) cfg.context = 8192;
    if (cfg.prompt_chunk < 1 || cfg.prompt_chunk > nemo::Model::kMaxPromptRows) {
        std::fprintf(stderr, "--prompt-chunk must be 1..%d\n", nemo::Model::kMaxPromptRows);
        return 2;
    }
    const bool have_prompt = !prompt_text.empty() || !tokens_arg.empty();
    if (serve && have_prompt) {
        std::fprintf(stderr, "error: --serve cannot be combined with -p/--prompt or --tokens\n");
        return 2;
    }
    if (serve && chat_mode) {
        std::fprintf(stderr, "error: --serve cannot be combined with --chat/--system\n");
        return 2;
    }
    if (chat_mode && !tokens_arg.empty()) {
        std::fprintf(stderr, "error: --tokens cannot be combined with --chat\n");
        return 2;
    }
    (void) chat_flag;
    // Default with no one-shot prompt is interactive chat, matching the Muse CLI.
    if (!serve && !chat_mode && !have_prompt) chat_mode = true;
    if (!max_new_set) {
        if (serve) max_new = 0;
        else if (chat_mode) max_new = 512;
    }
    if (max_new < 0) max_new = 0;
    if (!draft_dir.empty()) {
        if (temp > 0.f) {
            std::fprintf(stderr, "nemo: speculative decoding disabled for sampling (temp > 0)\n");
        } else {
            cfg.draft_dir = draft_dir;
        }
    }

    nemo::Engine engine;
    std::string err;
    auto t_load0 = std::chrono::steady_clock::now();
    if (!engine.init(model_path, cfg, err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    auto t_load1 = std::chrono::steady_clock::now();
    nemo::Model& model = engine.model;
    basalt::program::Tokenizer& tok = engine.tokenizer;

    if (serve) {
        nemo::ServerOptions so;
        so.host = host;
        so.port = port;
        so.model_id = model_id;
        so.spec_drafts = draft_k;
        so.max_new_default = max_new;
        if (!nemo::run_server(engine, so, err)) {
            std::fprintf(stderr, "server failed: %s\n", err.c_str());
            return 1;
        }
        return 0;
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
        for (size_t off = 0; off < count; off += (size_t) model.max_rows) {
            const int rows = (int) std::min((size_t) model.max_rows, count - off);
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
        for (size_t off = 0; off < count; off += (size_t) model.max_rows) {
            const int rows = (int) std::min((size_t) model.max_rows, count - off);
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
            std::vector<int32_t> text(prompt.begin(), prompt.end());
            auto emit = [&](int32_t token) -> bool {
                text.push_back(token);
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
                int k = (int) std::min<int64_t>(draft_k, std::max<int64_t>(0, rem - 1));
                int32_t drafts[8] = {};
                if (k > 0) {
                    if (!model.draft(text, P, k, drafts, err)) {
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
    nemo::SampleOptions sopt;
    sopt.temperature = temp;
    sopt.greedy = temp <= 0.f;
    sopt.top_p = top_p;
    sopt.top_k = (float) top_k;
    sopt.seed = seed;
    return run_chat_mode(engine, max_new, draft_k, sopt, reasoning_effort, system_prompt,
                         show_thinking, show_tokens, prompt_text, err);
}
