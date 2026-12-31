// Deterministic throughput benchmark for NemoChonk (mistral5/nemochonk GGUF).
//
// Measures prompt processing (pp) and greedy token generation (tg) at temperature 0
// across prose, code and structured inputs.  Each input reports medians over multiple
// repetitions plus speculative statistics, and can append summary rows to a CSV file
// for tracking optimizations over time.

#include "model.hpp"

#include "basalt/program/tokenizer.hpp"
#include "program/tokenizer/pretok_cased.hpp"

#include <cuda_profiler_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using namespace nemo;

namespace {

struct Options {
    std::string model;
    std::string label = "baseline";
    std::string csv;
    std::string inputs = "prose,code,structured";
    std::string draft_dir;
    int64_t ctx = 8192;
    int pp_tokens = 512;
    int tg_tokens = 128;
    int spec = 7;
    int runs = 5;
    int warmup = 1;
    int prompt_chunk = 128;
    int prompt_stream = 4096;
    size_t ram_gb = 0;
    size_t vram_gb = 0;
    bool profile = false;
};

void usage(const char* a0) {
    std::fprintf(stderr,
        "usage: %s MODEL.gguf [options]\n"
        "  --ctx N            context length (default 8192)\n"
        "  --pp N             prompt tokens for prefill benchmark (default 512)\n"
        "  --tg N             tokens generated for decode benchmark (default 128)\n"
        "  --spec N           speculative draft tokens 1..7, 0 disables (default 7; needs --draft)\n"
        "  --draft DIR        DFlash2 drafter directory (enables speculative decoding with --spec > 0)\n"
        "  --runs N           measured repetitions (default 5)\n"
        "  --warmup N         warmup repetitions (default 1)\n"
        "  --prompt-chunk N   prompt chunk size (default 128, max 320)\n"
        "  --prompt-stream N  long prompt chunk with experts streamed to the GPU (default 4096, 0 off)\n"
        "  --ram-gb N         host expert RAM budget in GiB\n"
        "  --vram-gb N        VRAM budget in GiB\n"
        "  --inputs LIST      comma-separated: prose,code,structured (default all)\n"
        "  --label TEXT       label for CSV row (default baseline)\n"
        "  --csv FILE         append median summary rows to CSV (header created if absent)\n"
        "  --profile          bracket measured runs with cudaProfilerStart/Stop (nsys/ncu capture)\n",
        a0);
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

std::string utc_now() {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
    gmtime_r(&t, &tm);
    char b[32];
    std::strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return b;
}

void pretok_mistral5(const char* text, size_t size, std::vector<size_t>& ends) {
    basalt::program::tokenizer::pretok_cased(text, size, ends, {false, true});
}

struct InputSpec {
    std::string name;
    std::string corpus;
};

const std::vector<InputSpec>& input_specs() {
    static const std::vector<InputSpec> specs = {
        {"prose",
         "The quick brown fox jumps over the lazy dog while the sun sets slowly behind the distant "
         "mountains. In a small workshop near the river, an engineer studies circuits, writes careful "
         "notes, and tests each design until it behaves exactly as expected. Reliable systems emerge "
         "from simple parts, clear measurements, and patience. Snow fell quietly across the valley as "
         "the evening train carried passengers toward the coast. A librarian sorted returned books, "
         "setting each volume beside the reading lamp before closing the oak cabinet. Meanwhile, a "
         "team of astronomers compared photographs of the same nebula, noting subtle changes in color "
         "and brightness from one month to the next. When the storm finally passed, the harbor looked "
         "calm again, with fishing boats resting in rows beneath a pale orange sky. Children ran along "
         "the seawall, laughing at the gulls and counting the waves that broke against the stones."},
        {"code",
         "#include <algorithm>\n"
         "#include <cstdint>\n"
         "#include <vector>\n\n"
         "struct Segment {\n"
         "    int64_t start;\n"
         "    int64_t length;\n"
         "    double weight;\n"
         "};\n\n"
         "static double score_segments(const std::vector<Segment>& items, int64_t limit) {\n"
         "    double total = 0.0;\n"
         "    std::vector<Segment> active;\n"
         "    for (const auto& seg : items) {\n"
         "        if (seg.start < 0 || seg.length <= 0) continue;\n"
         "        if (seg.start + seg.length > limit) break;\n"
         "        active.push_back(seg);\n"
         "    }\n"
         "    std::sort(active.begin(), active.end(), [](const Segment& a, const Segment& b) {\n"
         "        return a.start < b.start;\n"
         "    });\n"
         "    for (size_t i = 0; i < active.size(); ++i) {\n"
         "        const double overlap = i > 0 ? (double)(active[i - 1].start + active[i - 1].length) : 0.0;\n"
         "        total += active[i].weight * (active[i].length - std::min<double>(overlap, active[i].length));\n"
         "    }\n"
         "    return total;\n"
         "}\n\n"
         "def merge_intervals(intervals):\n"
         "    if not intervals:\n"
         "        return []\n"
         "    ordered = sorted(intervals, key=lambda pair: pair[0])\n"
         "    merged = [list(ordered[0])]\n"
         "    for lo, hi in ordered[1:]:\n"
         "        if lo <= merged[-1][1]:\n"
         "            merged[-1][1] = max(merged[-1][1], hi)\n"
         "        else:\n"
         "            merged.append([lo, hi])\n"
         "    return [tuple(pair) for pair in merged]\n"},
        {"structured",
         "{\n"
         "  \"service\": \"inference-gateway\",\n"
         "  \"version\": 4,\n"
         "  \"regions\": [\n"
         "    {\"id\": \"us-west\", \"replicas\": 3, \"healthy\": true, \"latency_ms\": 18},\n"
         "    {\"id\": \"us-east\", \"replicas\": 4, \"healthy\": true, \"latency_ms\": 21},\n"
         "    {\"id\": \"eu-central\", \"replicas\": 2, \"healthy\": false, \"latency_ms\": 44}\n"
         "  ],\n"
         "  \"limits\": {\"max_batch\": 64, \"max_tokens\": 4096, \"timeout_s\": 30},\n"
         "  \"rows\": [\n"
         "    {\"date\": \"2026-02-01\", \"model\": \"alpha\", \"requests\": 1204, \"errors\": 3, \"mean_ms\": 42.5},\n"
         "    {\"date\": \"2026-02-02\", \"model\": \"alpha\", \"requests\": 1388, \"errors\": 5, \"mean_ms\": 40.9},\n"
         "    {\"date\": \"2026-02-03\", \"model\": \"beta\", \"requests\": 994, \"errors\": 1, \"mean_ms\": 36.2},\n"
         "    {\"date\": \"2026-02-04\", \"model\": \"beta\", \"requests\": 1102, \"errors\": 2, \"mean_ms\": 37.8}\n"
         "  ],\n"
         "  \"notes\": [\"retry with backoff\", \"keep audit log\", \"validate schema before write\"],\n"
         "  \"checks\": {\"disk_free_gb\": 182.4, \"queue_depth\": 7, \"workers_ready\": 12}\n"
         "}\n"},
    };
    return specs;
}

struct GenStats {
    int64_t prompt_tokens = 0;
    int64_t generated = 0;
    int64_t rounds = 0;
    int64_t drafted = 0;
    int64_t accepted = 0;
    int64_t decoded_rows = 0;
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
};

bool make_prompt(basalt::program::Tokenizer& tok, const std::string& corpus, int n_tokens,
                 std::vector<int32_t>& out, std::string& err) {
    std::vector<int32_t> base;
    if (!tok.encode(corpus, true, {}, {}, base, err)) return false;
    std::vector<int32_t> clean;
    clean.reserve(base.size());
    for (int32_t t : base)
        if (!tok.is_special(t)) clean.push_back(t);
    if (clean.empty()) { err = "empty filtered benchmark corpus"; return false; }
    out.clear();
    out.reserve((size_t) n_tokens);
    size_t i = 0;
    while ((int) out.size() < n_tokens) {
        out.push_back(clean[i % clean.size()]);
        ++i;
    }
    return true;
}

// Mirrors the raw greedy decode loop in main.cpp, exposing timing/speculative stats.
bool generate(Model& model, basalt::program::Tokenizer& tok, const std::vector<int32_t>& prompt, int max_new,
              int draft_k, bool stop_eos, std::vector<int32_t>& out_tokens, GenStats& stats, std::string& err) {
    out_tokens.clear();
    stats = GenStats{};
    stats.prompt_tokens = (int64_t) prompt.size();
    const auto& m = model.meta();
    const int32_t eos_id = m.eos_id;
    if (prompt.empty()) { err = "empty prompt"; return false; }
    if ((int64_t) prompt.size() + max_new > model.context) { err = "prompt does not fit in context"; return false; }

    auto t0 = std::chrono::steady_clock::now();
    model.set_kv_rows((int64_t) prompt.size() + max_new);
    if (!model.reset_state(err)) return false;
    int32_t first = 0;
    const int64_t head = ((int64_t) prompt.size() - 1) / model.max_rows * model.max_rows;
    if (!model.forward_prompt(prompt.data(), head, 0, err)) return false;
    if (!model.forward_rows_argmax(prompt.data() + head, (int) ((int64_t) prompt.size() - head), head, first, err)) return false;
    out_tokens.push_back(first);
    stats.generated = 1;
    auto t1 = std::chrono::steady_clock::now();
    stats.prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const bool draft = model.has_draft() && draft_k > 0 && max_new > 1;
    int64_t pos = (int64_t) prompt.size();
    auto t2 = std::chrono::steady_clock::now();
    if (!draft) {
        int32_t cur = first;
        bool stopped = stop_eos && cur == eos_id;
        for (int step = 1; step < max_new && !stopped; ++step) {
            int32_t next = 0;
            if (!model.forward_token_argmax(cur, pos++, next, err)) return false;
            cur = next;
            out_tokens.push_back(cur);
            ++stats.generated;
            ++stats.decoded_rows;
            ++stats.rounds;
            if (stop_eos && cur == eos_id) stopped = true;
        }
    } else {
        int32_t anchor = first;
        std::vector<int32_t> text = prompt;
        text.push_back(first);
        bool stopped = stop_eos && anchor == eos_id;
        while (!stopped && (int64_t) stats.generated < (int64_t) max_new) {
            const int64_t P = pos;
            const int rem = max_new - (int) stats.generated;
            int k = (int) std::min<int64_t>(draft_k, std::max<int64_t>(0, rem - 1));
            int32_t drafts[8] = {};
            if (k > 0) {
                if (!model.draft(text, P, k, drafts, err)) return false;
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
            int emitted = 0;
            bool stop_now = false;
            for (int i = 0; i < A; ++i) {
                out_tokens.push_back(drafts[i]);
                ++emitted;
                ++stats.generated;
                if (stop_eos && drafts[i] == eos_id) { stop_now = true; break; }
            }
            int32_t next_anchor = -1;
            if (!stop_now) {
                next_anchor = model.verify_argmax(A < k ? A : k);
                out_tokens.push_back(next_anchor);
                ++stats.generated;
                if (stop_eos && next_anchor == eos_id) stop_now = true;
            }
            int kept = 1 + emitted;
            if (kept > 1 + k) kept = 1 + k;
            if (!model.settle_verify(kept, P, err)) return false;
            text.insert(text.end(), out_tokens.end() - (emitted + (stop_now && next_anchor < 0 ? 0 : 1)), out_tokens.end());
            pos = P + kept;
            if (stop_now) { stopped = true; break; }
            anchor = next_anchor;
        }
    }
    auto t3 = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    cudaStreamSynchronize(model.stream);
    (void) tok;
    return true;
}

struct KindResult {
    std::string name;
    double pp_ms = 0.0, pp_tps = 0.0;
    double tg_ms = 0.0, tg_tps = 0.0;
    double acc = 0.0, rows_per_tok = 0.0;
};

double geomean(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0.0;
    for (double x : v) s += std::log(std::max(x, 1e-12));
    return std::exp(s / (double) v.size());
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing argument for %s\n", name); std::exit(2); }
            return argv[++i];
        };
        if (a == "--ctx") o.ctx = std::stoll(need("--ctx"));
        else if (a == "--pp") o.pp_tokens = std::stoi(need("--pp"));
        else if (a == "--tg") o.tg_tokens = std::stoi(need("--tg"));
        else if (a == "--spec") o.spec = std::stoi(need("--spec"));
        else if (a == "--draft") o.draft_dir = need("--draft");
        else if (a == "--runs") o.runs = std::stoi(need("--runs"));
        else if (a == "--warmup") o.warmup = std::stoi(need("--warmup"));
        else if (a == "--prompt-stream") o.prompt_stream = std::stoi(need("--prompt-stream"));
        else if (a == "--prompt-chunk") o.prompt_chunk = std::stoi(need("--prompt-chunk"));
        else if (a == "--ram-gb") o.ram_gb = (size_t) (std::stod(need("--ram-gb")) * (1ull << 30));
        else if (a == "--vram-gb") o.vram_gb = (size_t) (std::stod(need("--vram-gb")) * (1ull << 30));
        else if (a == "--inputs") o.inputs = need("--inputs");
        else if (a == "--label") o.label = need("--label");
        else if (a == "--csv") o.csv = need("--csv");
        else if (a == "--profile") o.profile = true;
        else if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "unknown arg %s\n", a.c_str());
            usage(argv[0]);
            return 2;
        } else {
            if (!o.model.empty()) { std::fprintf(stderr, "unexpected argument %s\n", a.c_str()); return 2; }
            o.model = a;
        }
    }
    if (o.model.empty()) { std::fprintf(stderr, "error: model file is required\n\n"); usage(argv[0]); return 2; }
    if (o.pp_tokens < 1 || o.tg_tokens < 1 || o.runs < 1 || o.ctx < 1024) {
        std::fprintf(stderr, "invalid benchmark parameters\n");
        return 2;
    }
    if (o.prompt_chunk < 1 || o.prompt_chunk > Model::kMaxPromptRows) {
        std::fprintf(stderr, "--prompt-chunk must be 1..%d\n", Model::kMaxPromptRows);
        return 2;
    }
    if (o.spec < 0 || o.spec > DraftModel::kMaxDrafts) {
        std::fprintf(stderr, "--spec must be 0..%d\n", DraftModel::kMaxDrafts);
        return 2;
    }
    if ((int64_t) o.pp_tokens + o.tg_tokens + 16 > o.ctx) {
        std::fprintf(stderr, "pp + tg does not fit in --ctx %lld\n", (long long) o.ctx);
        return 2;
    }

    std::vector<InputSpec> selected;
    {
        size_t pos = 0;
        while (pos <= o.inputs.size()) {
            size_t comma = o.inputs.find(',', pos);
            std::string name = o.inputs.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            if (!name.empty()) {
                bool found = false;
                for (const InputSpec& s : input_specs()) {
                    if (s.name == name) { selected.push_back(s); found = true; break; }
                }
                if (!found) { std::fprintf(stderr, "unknown input kind %s\n", name.c_str()); return 2; }
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }
    if (selected.empty()) { std::fprintf(stderr, "no input kinds selected\n"); return 2; }

    Config cfg;
    cfg.context = o.ctx;
    cfg.prompt_chunk = o.prompt_chunk;
    cfg.prompt_stream = o.prompt_stream;
    if (o.ram_gb) cfg.ram_budget = o.ram_gb;
    if (o.vram_gb) cfg.vram_budget = o.vram_gb;
    if (!o.draft_dir.empty() && o.spec > 0) cfg.draft_dir = o.draft_dir;

    Model model;
    std::string err;
    if (!model.load(o.model, cfg, err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    const int spec_eff = model.has_draft() ? o.spec : 0;

    basalt::program::Tokenizer tok;
    tok.set_pretokenize(pretok_mistral5);
    tok.set_ignore_merges(true);
    if (!tok.load(model.gg.meta.vocab_json, model.gg.meta.merges_txt, model.gg.meta.types_json, err)) {
        std::fprintf(stderr, "tokenizer load failed: %s\n", err.c_str());
        return 1;
    }

    std::vector<int32_t> out;
    GenStats st;
    std::vector<KindResult> results;

    std::printf("# nemo-bench ctx=%lld pp=%d tg=%d spec=%d runs=%d warmup=%d chunk=%d\n",
                (long long) o.ctx, o.pp_tokens, o.tg_tokens, spec_eff, o.runs, o.warmup, o.prompt_chunk);
    std::printf("input,run,pp_tokens,pp_ms,pp_tok_s,tg_tokens,tg_ms,tg_tok_s,drafted,accepted,decoded_rows\n");
    std::fflush(stdout);
    if (o.profile) cudaProfilerStart();

    for (const InputSpec& spec : selected) {
        std::vector<int32_t> pp_prompt, tg_prompt;
        if (!make_prompt(tok, spec.corpus, o.pp_tokens, pp_prompt, err) ||
            !make_prompt(tok, spec.corpus, std::min(o.pp_tokens, 128), tg_prompt, err)) {
            std::fprintf(stderr, "prompt setup failed for %s: %s\n", spec.name.c_str(), err.c_str());
            return 1;
        }
        for (int i = 0; i < o.warmup; ++i) {
            if (!generate(model, tok, pp_prompt, 1, spec_eff, false, out, st, err)) {
                std::fprintf(stderr, "warmup pp failed for %s: %s\n", spec.name.c_str(), err.c_str());
                return 1;
            }
            if (!generate(model, tok, tg_prompt, o.tg_tokens + 1, spec_eff, false, out, st, err)) {
                std::fprintf(stderr, "warmup tg failed for %s: %s\n", spec.name.c_str(), err.c_str());
                return 1;
            }
        }
        std::vector<double> pp_ms, pp_tps, tg_ms, tg_tps;
        int64_t acc_drafted = 0, acc_accepted = 0, acc_rows = 0, acc_tok = 0;
        for (int r = 0; r < o.runs; ++r) {
            if (!generate(model, tok, pp_prompt, 1, spec_eff, false, out, st, err)) {
                std::fprintf(stderr, "pp run failed for %s: %s\n", spec.name.c_str(), err.c_str());
                return 1;
            }
            const double pms = st.prompt_ms;
            const double ptps = pms > 0.0 ? (double) o.pp_tokens / (pms / 1000.0) : 0.0;

            if (!generate(model, tok, tg_prompt, o.tg_tokens + 1, spec_eff, false, out, st, err)) {
                std::fprintf(stderr, "tg run failed for %s: %s\n", spec.name.c_str(), err.c_str());
                return 1;
            }
            const double dtok = (double) std::max<int64_t>(0, st.generated - 1);
            const double tms = st.decode_ms;
            const double ttps = tms > 0.0 ? dtok / (tms / 1000.0) : 0.0;
            pp_ms.push_back(pms);
            pp_tps.push_back(ptps);
            tg_ms.push_back(tms);
            tg_tps.push_back(ttps);
            acc_drafted += st.drafted;
            acc_accepted += st.accepted;
            acc_rows += st.decoded_rows;
            acc_tok += (int64_t) dtok;

            std::printf("%s,%d,%d,%.3f,%.2f,%lld,%.3f,%.2f,%lld,%lld,%lld\n",
                        spec.name.c_str(), r + 1, o.pp_tokens, pms, ptps, (long long) dtok, tms, ttps,
                        (long long) st.drafted, (long long) st.accepted, (long long) st.decoded_rows);
            std::fflush(stdout);
        }
        KindResult kr;
        kr.name = spec.name;
        kr.pp_ms = median(pp_ms);
        kr.pp_tps = median(pp_tps);
        kr.tg_ms = median(tg_ms);
        kr.tg_tps = median(tg_tps);
        kr.acc = acc_drafted > 0 ? 100.0 * (double) acc_accepted / (double) acc_drafted : 0.0;
        kr.rows_per_tok = acc_tok > 0 ? (double) acc_rows / (double) acc_tok : 0.0;
        results.push_back(kr);
        std::printf("# %s median pp=%.2f tok/s (%.3f ms) | tg=%.2f tok/s (%.3f ms) | spec_acc=%.1f%% rows/tok=%.2f\n",
                    spec.name.c_str(), kr.pp_tps, kr.pp_ms, kr.tg_tps, kr.tg_ms, kr.acc, kr.rows_per_tok);
        std::fflush(stdout);
    }
    if (o.profile) cudaProfilerStop();

    KindResult all;
    all.name = "all";
    {
        std::vector<double> a, b, c, d;
        double acc = 0.0, rows = 0.0;
        for (const KindResult& kr : results) {
            a.push_back(kr.pp_ms); b.push_back(kr.pp_tps);
            c.push_back(kr.tg_ms); d.push_back(kr.tg_tps);
            acc += kr.acc; rows += kr.rows_per_tok;
        }
        all.pp_ms = geomean(a); all.pp_tps = geomean(b);
        all.tg_ms = geomean(c); all.tg_tps = geomean(d);
        all.acc = acc / (double) results.size();
        all.rows_per_tok = rows / (double) results.size();
        std::printf("# all geomean pp=%.2f tok/s (%.3f ms) | tg=%.2f tok/s (%.3f ms) | spec_acc=%.1f%% rows/tok=%.2f\n",
                    all.pp_tps, all.pp_ms, all.tg_tps, all.tg_ms, all.acc, all.rows_per_tok);
        std::fflush(stdout);
    }

    if (!o.csv.empty()) {
        bool exists = false;
        {
            std::ifstream in(o.csv);
            exists = in.good() && in.peek() != std::ifstream::traits_type::eof();
        }
        std::ofstream f(o.csv, std::ios::app);
        if (!f) { std::fprintf(stderr, "cannot open csv %s\n", o.csv.c_str()); return 1; }
        if (!exists) {
            f << "timestamp,label,model,ctx,input,pp_tokens,pp_ms,pp_tok_s,tg_tokens,tg_ms,tg_tok_s,"
                 "spec,spec_acc_pct,rows_per_tok,runs,warmup,prompt_chunk\n";
        }
        const std::string ts = utc_now();
        auto append = [&](const KindResult& kr) {
            f << ts << ',' << o.label << ',' << "nemochonk-nano-95b-a7b" << ',' << o.ctx << ','
              << kr.name << ',' << o.pp_tokens << ',' << kr.pp_ms << ',' << kr.pp_tps << ','
              << o.tg_tokens << ',' << kr.tg_ms << ',' << kr.tg_tps << ','
              << spec_eff << ',' << kr.acc << ',' << kr.rows_per_tok << ','
              << o.runs << ',' << o.warmup << ',' << o.prompt_chunk << '\n';
        };
        for (const KindResult& kr : results) append(kr);
        if (results.size() > 1) append(all);
        if (!f) { std::fprintf(stderr, "failed writing csv %s\n", o.csv.c_str()); return 1; }
    }
    return 0;
}
