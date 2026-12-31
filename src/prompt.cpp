// Long prompt chunks. The small-chunk path (forward_impl) computes experts that are not in VRAM on the CPU, which
// reads most of the host experts again for every 64 rows. Here a chunk is up to `stream_rows` rows, taken layer by layer:
// the mixers run in slices of `max_rows` rows (the same kernels and slices as forward_impl), then every expert the
// chunk uses runs on the GPU once, over all its rows. Experts in host RAM pass through a small ring of VRAM slots.
// Matrix products run on the int8 tensor cores (basalt's build of ggml's MMQ kernels), which need many rows to pay off.
#include "model.hpp"

#include "cuda_util.hpp"
#include "nemo_ops.hpp"

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <utility>
#include <vector>

namespace nemo {

namespace m5 = basalt::models::mistral5;
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

namespace {

struct StreamTiming {
    double total = 0, ids_wait = 0, plan = 0, tail = 0;
    int64_t calls = 0, rows = 0, streamed = 0, resident = 0, batches = 0, swaps = 0;
    ~StreamTiming() {
        if (!calls || !std::getenv("NEMO_TIMING")) return;
        std::fprintf(stderr,
                     "STREAM_TIMING calls=%lld rows=%lld total=%.1fms ids_wait=%.1f plan=%.1f tail=%.1f | "
                     "experts streamed=%lld resident=%lld batches=%lld swaps=%lld\n",
                     (long long) calls, (long long) rows, total, ids_wait, plan, tail, (long long) streamed,
                     (long long) resident, (long long) batches, (long long) swaps);
    }
} g_st;

}  // namespace

void Model::setup_stream() {
    stream_rows = 0;
    if (cfg.prompt_stream <= max_rows) return;
    size_t stride = 0;
    for (const auto& L : layers) {
        if (!L.is_moe) continue;
        stride = std::max(stride, (size_t) L.vram_stride);
    }
    if (!stride) return;
    const auto& m = gg.meta;
    std::set<std::pair<int, int>> tiles;
    auto usable = [&](int type, int n_out) {
        if (!mmq::supported(type) || !mmq::fits(type, n_out)) return false;
        if (tiles.insert({type, n_out}).second) mmq::load(type, n_out, true);
        return true;
    };
    for (const auto& L : layers) {
        for (const Mat* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.wgate, &L.attn_q, &L.attn_o, &L.ffn_up, &L.ffn_down, &L.latent_down,
                             &L.latent_up, &L.shexp_up, &L.shexp_down})
            if (w->dev && !usable(w->type, w->n_out)) return;
        if (L.is_moe && (!usable(L.up_type, 4096) || !usable(L.down_type, m.latent))) return;
    }
    ps.mmq = new mmq::Context();
    const size_t N = (size_t) cfg.prompt_stream, E = (size_t) m.n_embd, U = (size_t) m.n_used;
    stream_slot_bytes = (stride + 255) & ~(size_t) 255;
    ps.streams = (float*) alloc_dev(N * 3 * E * 4);
    ps.shared = (float*) alloc_dev(N * E * 4);
    ps.latent = (float*) alloc_dev(N * m.latent * 4);
    ps.expert_out = (float*) alloc_dev(N * U * m.latent * 4);
    ps.weights = (float*) alloc_dev(N * U * 4);
    ps.ids = (int32_t*) alloc_dev(N * U * 4);
    ps.pos = (int32_t*) alloc_dev(N * 4);
    ps.no_host = (int32_t*) alloc_dev((size_t) max_pairs * 4);
    CUDA_CHECK(cudaMemset(ps.no_host, 0xff, (size_t) max_pairs * 4));
    ps.xq = (uint8_t*) alloc_dev(mmq::q8_bytes(max_rows, 12288));
    // Expert batches use the small path's expert scratch: latent rows and hidden rows quantized, hidden rows as floats.
    auto batch_bytes = [&](int64_t n) { return mmq::q8_bytes(n, m.latent) + mmq::q8_bytes(n, 4096) + (size_t) n * 4096 * 4 + 768; };
    ps.batch_pairs = 64;
    while (batch_bytes(ps.batch_pairs + 64) <= ex_scratch_bytes) ps.batch_pairs += 64;
    if (batch_bytes(ps.batch_pairs) > ex_scratch_bytes) throw std::runtime_error("expert scratch too small for --prompt-stream");
    ps.iota = (int32_t*) alloc_dev((size_t) ps.batch_pairs * 4);
    mmq::iota(ps.iota, ps.batch_pairs, stream);
    ps.slots = (uint8_t*) alloc_dev(stream_slot_bytes * kStreamSegments * kStreamSegmentSlots);
    // Plan arrays: a batch holds at least one group, and an expert is split only when it fills a batch.
    ps.max_groups = (size_t) m.n_experts + N * U / (size_t) ps.batch_pairs + 1;
    ps.max_batches = ps.max_groups;
    ps.plan_bytes = ps.max_groups * 16 + (ps.max_groups + ps.max_batches) * 4 + 2 * N * U * 4;
    ps.plan_dev = (uint8_t*) alloc_dev(ps.plan_bytes);
    auto halloc = [&](size_t bytes) {
        void* p = nullptr;
        CUDA_CHECK(cudaHostAlloc(&p, bytes, cudaHostAllocDefault));
        return p;
    };
    ps.plan_host = (uint8_t*) halloc(ps.plan_bytes);
    ps.ids_host = (int32_t*) halloc(N * U * 4);
    ps.pos_host = (int32_t*) halloc(N * 4);
    // Embeddings on the way in, then the drafter's five taps on the way out.
    ps.rows_host = (float*) halloc((drafter.active ? 5 : 1) * N * E * 4);
    for (auto& ev : ps.filled) CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    for (auto& ev : ps.used) CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ps.ids_ready, cudaEventDisableTiming));
    late.plan_bytes = ((size_t) kLateGroups * 8 + (kLateGroups + 3) * 4 + (size_t) max_pairs * 8 + 255) & ~(size_t) 255;
    late.plan_host = (uint8_t*) halloc(late.plan_bytes * (size_t) n_moe);
    late.plan_dev = (uint8_t*) alloc_dev(late.plan_bytes * (size_t) n_moe);
    CUDA_CHECK(cudaEventCreateWithFlags(&late.ready, cudaEventDisableTiming));
    for (auto& ev : late.used) CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    stream_rows = cfg.prompt_stream;
}

void Model::destroy_stream() {
    for (void* p : {(void*) ps.plan_host, (void*) ps.ids_host, (void*) ps.pos_host, (void*) ps.rows_host,
                    (void*) late.plan_host})
        if (p) cudaFreeHost(p);
    for (auto ev : ps.filled) if (ev) cudaEventDestroy(ev);
    for (auto ev : ps.used) if (ev) cudaEventDestroy(ev);
    if (ps.ids_ready) cudaEventDestroy(ps.ids_ready);
    if (late.ready) cudaEventDestroy(late.ready);
    for (auto ev : late.used) if (ev) cudaEventDestroy(ev);
    delete static_cast<mmq::Context*>(ps.mmq);
    ps = {};
    late = {};
    stream_rows = 0;
}

// y = W x for `rows` rows on the tensor cores (`ld` floats from one row of y to the next). `prev_type`: the weight
// type of the previous call when it had the same `x`, whose quantized rows are used again if the layout is the same.
void Model::mmq_mul(const Mat& w, const float* x, float* y, int ld, int rows, int prev_type) {
    constexpr int kQ4K = 12;   // the only type here with one scale per 128 values
    if (prev_type < 0 || (prev_type == kQ4K) != (w.type == kQ4K))
        mmq::quantize(x, nullptr, ps.xq, w.type, w.n_in, w.n_in, rows, stream);
    mmq::Product p;
    p.w = w.dev;
    p.type = w.type;
    p.w_rows = w.n_out;
    p.w_cols = w.n_in;
    p.expert_bytes = mmq::matrix_bytes(w.type, w.n_out, w.n_in);
    p.n = 1;
    p.xq = ps.xq;
    p.total_rows = p.max_rows = rows;
    p.dst = y;
    p.ld_dst = ld;
    static_cast<mmq::Context*>(ps.mmq)->run(p, stream);
}

// Runs the routed experts of `rows` rows (ids already in ps.ids_host) into ps.expert_out, one latent vector per
// (row, rank) pair.
void Model::stream_experts(Layer& L, int rows) {
    const auto& m = gg.meta;
    cudaStream_t st = stream;
    const int pairs = rows * m.n_used;
    int count[513] = {}, start[513];
    for (int p = 0; p < pairs; ++p) ++count[ps.ids_host[p]];
    start[0] = 0;
    for (int e = 0; e < m.n_experts; ++e) start[e + 1] = start[e] + count[e];

    uint64_t* g_ptr = (uint64_t*) ps.plan_host;
    uint64_t* g_down = g_ptr + ps.max_groups;
    int32_t* g_start = (int32_t*) (g_down + ps.max_groups);
    int32_t* e_dst = g_start + ps.max_groups + ps.max_batches;
    int32_t* e_tok = e_dst + pairs;
    const size_t plan_used = (size_t) ((uint8_t*) (e_tok + pairs) - ps.plan_host);
    auto on_dev = [&](const void* h) { return ps.plan_dev + ((const uint8_t*) h - ps.plan_host); };

    // Experts already in VRAM first: they run while the first segment is on its way.
    int order[512], n_order = 0;
    for (int e = 0; e < m.n_experts; ++e) if (count[e] && L.host_slot[(size_t) e] < 0) order[n_order++] = e;
    const int n_resident = n_order;
    for (int e = 0; e < m.n_experts; ++e) if (count[e] && L.host_slot[(size_t) e] >= 0) order[n_order++] = e;
    // Experts with similar row counts share a launch, whose grid follows its largest one.
    auto more_rows = [&](int a, int b) { return count[a] != count[b] ? count[a] > count[b] : a < b; };
    std::sort(order, order + n_resident, more_rows);
    std::sort(order + n_resident, order + n_order, more_rows);

    // Entries sorted by expert in run order.
    int at[512], fill = 0;
    for (int i = 0; i < n_order; ++i) { at[order[i]] = fill; fill += count[order[i]]; }
    for (int p = 0; p < pairs; ++p) {
        const int q = at[ps.ids_host[p]]++;
        e_dst[q] = p;
        e_tok[q] = p / m.n_used;
    }

    struct Batch { int g0, s0, n, ent0, ents, most, seg; bool first_of_seg, last_of_seg; };
    static thread_local std::vector<Batch> batches;
    struct Fill { int seg, i0, n; };
    static thread_local std::vector<Fill> fills;
    batches.clear();
    fills.clear();
    int ng = 0, ns = 0, ent = 0;
    auto open_batch = [&](int seg) { batches.push_back({ng, ns, 0, ent, 0, 0, seg, false, false}); };
    auto close_batch = [&]() {
        g_start[ns++] = batches.back().ents;
    };
    auto add_expert = [&](uint64_t blob, int rows_of, int seg) {
        while (rows_of > 0) {
            // A new batch rather than a split, unless the expert alone overfills one.
            if (batches.back().ents && batches.back().ents + std::min(rows_of, ps.batch_pairs) > ps.batch_pairs) {
                close_batch();
                open_batch(seg);
            }
            Batch& b = batches.back();
            const int n = std::min(rows_of, ps.batch_pairs - b.ents);
            g_down[ng] = blob + L.up_size;
            g_ptr[ng++] = blob;
            b.most = std::max(b.most, n);
            g_start[ns++] = b.ents;
            b.ents += n;
            ent += n;
            ++b.n;
            rows_of -= n;
        }
    };
    if (n_resident) {
        open_batch(-1);
        for (int i = 0; i < n_resident; ++i) add_expert(L.blob_table_host[(size_t) order[i]], count[order[i]], -1);
        close_batch();
    }
    for (int i = n_resident; i < n_order; i += kStreamSegmentSlots) {
        const int seg = ps.next_segment;
        ps.next_segment = (seg + 1) % kStreamSegments;
        const int n = std::min(kStreamSegmentSlots, n_order - i);
        fills.push_back({seg, i, n});
        open_batch(seg);
        batches.back().first_of_seg = true;
        for (int j = 0; j < n; ++j)
            add_expert((uint64_t) (uintptr_t) (ps.slots + (size_t) (seg * kStreamSegmentSlots + j) * stream_slot_bytes),
                       count[order[i + j]], seg);
        close_batch();
        batches.back().last_of_seg = true;
    }
    CUDA_CHECK(cudaMemcpyAsync(ps.plan_dev, ps.plan_host, plan_used, cudaMemcpyHostToDevice, st));

    const int W = m.latent;
    auto& ctx = *static_cast<mmq::Context*>(ps.mmq);
    uint8_t* lat_q = (uint8_t*) ex_scratch;
    uint8_t* hid_q = lat_q + ((mmq::q8_bytes(ps.batch_pairs, W) + 255) & ~(size_t) 255);
    float* hidden = (float*) (hid_q + ((mmq::q8_bytes(ps.batch_pairs, 4096) + 255) & ~(size_t) 255));

    size_t f = 0;
    auto start_fill = [&]() {
        if (f >= fills.size()) return;
        const Fill& F = fills[f++];
        CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ps.used[F.seg], 0));
        for (int j = 0; j < F.n; ++j) {
            const int e = order[F.i0 + j];
            CUDA_CHECK(cudaMemcpyAsync(ps.slots + (size_t) (F.seg * kStreamSegmentSlots + j) * stream_slot_bytes,
                                       L.host_base + (size_t) L.host_slot[(size_t) e] * L.host_stride,
                                       (size_t) L.blob_size, cudaMemcpyHostToDevice, copy_stream));
        }
        CUDA_CHECK(cudaEventRecord(ps.filled[F.seg], copy_stream));
    };
    // A segment's `used` event must be recorded before its next fill waits on it.
    for (int i = 0; i < kStreamSegments; ++i) start_fill();
    for (size_t i = 0; i < batches.size(); ++i) {
        const Batch& b = batches[i];
        if (b.first_of_seg) CUDA_CHECK(cudaStreamWaitEvent(st, ps.filled[b.seg], 0));
        const int32_t* bounds = (const int32_t*) on_dev(g_start + b.s0);
        mmq::quantize(ps.latent, (const int32_t*) on_dev(e_tok + b.ent0), lat_q, L.up_type, W, W, b.ents, st);
        mmq::Product p;
        p.type = L.up_type;
        p.w_rows = 4096;
        p.w_cols = W;
        p.n = b.n;
        p.xq = lat_q;
        p.bounds = bounds;
        p.ids = ps.iota;
        p.total_rows = b.ents;
        p.max_rows = b.most;
        p.dst = hidden;
        p.ld_dst = 4096;
        p.w_ptrs = (const void* const*) on_dev(g_ptr + b.g0);
        ctx.run(p, st);
        m5::relu2(hidden, hidden, (int64_t) b.ents * 4096, 16.f, st);
        mmq::quantize(hidden, nullptr, hid_q, L.down_type, 4096, 4096, b.ents, st);
        p.type = L.down_type;
        p.w_rows = W;
        p.w_cols = 4096;
        p.xq = hid_q;
        p.ids = (const int32_t*) on_dev(e_dst + b.ent0);
        p.dst = ps.expert_out;
        p.ld_dst = W;
        p.w_ptrs = (const void* const*) on_dev(g_down + b.g0);
        ctx.run(p, st);
        if (b.last_of_seg) {
            CUDA_CHECK(cudaEventRecord(ps.used[b.seg], st));
            start_fill();
        }
    }
    g_st.streamed += n_order - n_resident;
    g_st.resident += n_resident;
    g_st.batches += (int64_t) batches.size();
}

// Counts a long chunk's routed experts and exchanges the most used ones in RAM with the least used ones in VRAM.
int Model::rebalance_experts(Layer& L, int rows, int swap_cap) {
    const auto& m = gg.meta;
    for (int p = 0; p < rows * m.n_used; ++p) {
        const size_t e = (size_t) ps.ids_host[p];
        L.heat[e] += L.heat_unit * heat_prompt;
    }
    if (!expert_cache || swap_cap <= 0) return 0;
    std::vector<int> in, out;
    for (int e = 0; e < m.n_experts; ++e) (L.host_slot[(size_t) e] >= 0 ? in : out).push_back(e);
    auto uses = [&](int e) { return L.heat[(size_t) e]; };
    const size_t n = std::min({(size_t) swap_cap, in.size(), out.size()});
    std::partial_sort(in.begin(), in.begin() + (long) n, in.end(),
                      [&](int a, int b) { return uses(a) != uses(b) ? uses(a) > uses(b) : a < b; });
    std::partial_sort(out.begin(), out.begin() + (long) n, out.end(),
                      [&](int a, int b) { return uses(a) != uses(b) ? uses(a) < uses(b) : a < b; });
    int done = 0;
    for (size_t i = 0; i < n; ++i, ++done) {
        const int victim = L.free_vram.empty() ? out[i] : -1;
        if (victim >= 0 && uses(in[i]) <= uses(victim)) break;
        swap_expert(L, in[i], victim, stream);
    }
    if (done) upload_blob_table(L);
    return done;
}

bool Model::forward_stream(const int32_t* tokens, int rows, int64_t pos0, std::string& err) {
    try {
        if (rows < 1 || rows > stream_rows) throw std::runtime_error("forward_stream: bad row count");
        const auto& m = gg.meta;
        const int E = m.n_embd, U = m.n_used, W = m.latent;
        const size_t N = (size_t) stream_rows;
        cudaStream_t st = stream;
        const double t0 = now_ms();
        const bool taps = drafter.active;
        CUDA_CHECK(cudaStreamSynchronize(evict_stream));
        need_kv_rows(pos0 + rows);

        for (int r = 0; r < rows; ++r) {
            const uint16_t* src = (const uint16_t*) (embed_data + (size_t) tokens[r] * E * 2);
            uint32_t* dst = (uint32_t*) (ps.rows_host + (size_t) r * E);
            for (int i = 0; i < E; ++i) dst[i] = (uint32_t) src[i] << 16;   // bf16 to fp32
            ps.pos_host[r] = (int32_t) (pos0 + r);
        }
        CUDA_CHECK(cudaMemcpyAsync(ps.pos, ps.pos_host, (size_t) rows * 4, cudaMemcpyHostToDevice, st));
        auto slices = [&](auto&& fn) {
            for (int r0 = 0; r0 < rows; r0 += max_rows) fn(r0, std::min(max_rows, rows - r0));
        };
        slices([&](int r0, int n) {
            CUDA_CHECK(cudaMemcpyAsync(emb_dev, ps.rows_host + (size_t) r0 * E, (size_t) n * E * 4, cudaMemcpyHostToDevice, st));
            m5::replicate_streams(emb_dev, n, E, ps.streams + (size_t) r0 * 3 * E, st);
        });
        auto tap = [&](int slot, int r0, int n, const float* src) {
            if (taps)
                CUDA_CHECK(cudaMemcpyAsync(ps.rows_host + ((size_t) slot * N + (size_t) r0) * E, src, (size_t) n * E * 4,
                                           cudaMemcpyDeviceToHost, st));
        };

        const Layer* moe = nullptr;   // the previous layer, when its MoE output is not in the streams yet
        // The previous layer's MoE output for a slice, as the pending update of the slice's next stream step.
        struct Pending { const float *upd = nullptr, *upd2 = nullptr, *write = nullptr, *mix = nullptr; };
        auto step = [&](Pending& pd, int r0, int n, const float* rw0, const float* n0, float* o0, const float* rw1,
                        const float* n1, float* o1, int reads) {
            stream_step_nemo(ps.streams + (size_t) r0 * 3 * E, pd.upd, pd.upd2, pd.write, pd.mix, rw0, n0, o0, rw1, n1, o1,
                             reads, m.rms_eps, n, E, st);
            pd = {};
        };
        auto finish_moe = [&](int r0, int n) -> Pending {
            if (!moe) return {};
            m5::latent_combine_map(ps.expert_out + (size_t) r0 * U * W, host_expert_out, ps.no_host,
                                   ps.weights + (size_t) r0 * U, n, U, W, moe->routed_norm, m.rms_eps, latent_norm, st);
            mmq_mul(moe->latent_up, latent_norm, latent_up_out, E, n);
            return {ps.shared + (size_t) r0 * E, latent_up_out, moe->hc_ffn_write, moe->hc_ffn_mix_diag};
        };
        auto mlp = [&](const Mat& up, const Mat& down, const float* x, float* out, int n) {
            mmq_mul(up, x, ff_h, up.n_out, n);
            m5::relu2(ff_h, ff_h, (int64_t) n * up.n_out, 16.f, st);
            mmq_mul(down, ff_h, out, down.n_out, n);
        };

        for (int il = 0; il < m.n_layers; ++il) {
            // Layers without a MoE leave their update pending across the layer boundary; keep it inside the slice loop by
            // running the following layers' slices together up to the next MoE.
            int last = il;
            while (!layers[(size_t) last].is_moe && last + 1 < m.n_layers) ++last;
            slices([&](int r0, int n) {
                Pending pd = finish_moe(r0, n);
                for (int l = il; l <= last; ++l) {
                    const Layer& Q = layers[(size_t) l];
                    if (Q.is_moe) step(pd, r0, n, Q.hc_moe_read, Q.ffn_pre_exp_norm, xr, Q.hc_attn_read, Q.attn_norm, xa, 2);
                    else step(pd, r0, n, Q.hc_attn_read, Q.attn_norm, xa, nullptr, nullptr, nullptr, 1);
                    if (l == 1) tap(0, r0, n, xa);
                    else if (l == 11) tap(1, r0, n, xa);
                    else if (l == 20) tap(2, r0, n, xa);
                    else if (l == 30) tap(3, r0, n, xa);
                    run_mixer(Q, xa, upd, ps.pos + r0, n, pos0 + r0, false, true);
                    pd = {upd, nullptr, Q.hc_attn_write, Q.hc_attn_mix_diag};
                    if (!Q.ffn_norm) continue;
                    step(pd, r0, n, Q.hc_ffn_read, Q.ffn_norm, xf, nullptr, nullptr, nullptr, 1);
                    if (!Q.is_moe) {
                        mlp(Q.ffn_up, Q.ffn_down, xf, upd, n);
                        pd = {upd, nullptr, Q.hc_ffn_write, Q.hc_ffn_mix_diag};
                        continue;
                    }
                    mlp(Q.shexp_up, Q.shexp_down, xf, ps.shared + (size_t) r0 * E, n);
                    bk::RouterArgs ra;
                    ra.n_expert = m.n_experts;
                    ra.n_embd = E;
                    ra.k = U;
                    ra.weight_scale = m.expert_scale;
                    ra.gate = bk::RouterGate::Sigmoid;
                    bk::router(xr, Q.router.dev, Q.router_bias, n, ra, router_logits, ps.ids + (size_t) r0 * U,
                               ps.weights + (size_t) r0 * U, st);
                    mmq_mul(Q.latent_down, xr, ps.latent + (size_t) r0 * W, W, n);
                }
                if (pd.upd)   // the last layers have no MoE: nothing may stay pending when the slice ends
                    step(pd, r0, n, hc_head_read, output_norm, hidden_out, nullptr, nullptr, nullptr, 1);
                if (last + 1 == m.n_layers && !layers[(size_t) last].is_moe) tap(4, r0, n, hidden_out);
            });
            il = last;
            Layer& M = layers[(size_t) last];
            moe = nullptr;
            if (!M.is_moe) break;
            moe = &M;
            CUDA_CHECK(cudaMemcpyAsync(ps.ids_host, ps.ids, (size_t) rows * U * 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaEventRecord(ps.ids_ready, st));
            const double t1 = now_ms();
            event_sync_spin(ps.ids_ready);
            const double t2 = now_ms();
            stream_experts(M, rows);
            g_st.swaps += rebalance_experts(M, rows, stream_max_swaps);
            g_st.ids_wait += t2 - t1;
            g_st.plan += now_ms() - t2;
        }
        const double t3 = now_ms();
        if (taps) {
            if (moe) {
                slices([&](int r0, int n) {
                    Pending pd = finish_moe(r0, n);
                    step(pd, r0, n, hc_head_read, output_norm, hidden_out, nullptr, nullptr, nullptr, 1);
                    tap(4, r0, n, hidden_out);
                });
            }
            slices([&](int r0, int n) {
                stream_sync_spin(st);   // commit_taps reuses its position buffer
                for (int s = 0; s < 5; ++s)
                    CUDA_CHECK(cudaMemcpy2DAsync(drafter.tap_buf + (size_t) s * E, (size_t) 5 * E * 4,
                                                 ps.rows_host + ((size_t) s * N + (size_t) r0) * E, (size_t) E * 4, (size_t) E * 4,
                                                 (size_t) n, cudaMemcpyHostToDevice, st));
                if (!drafter.commit_taps(drafter.tap_buf, n, pos0 + r0, st, err)) throw std::runtime_error(err);
            });
        }
        stream_sync_spin(st);
        g_st.tail += now_ms() - t3;
        g_st.total += now_ms() - t0;
        ++g_st.calls;
        g_st.rows += rows;
        pos = pos0 + rows;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool Model::forward_prompt(const int32_t* tokens, int64_t count, int64_t pos0, std::string& err) {
    while (count > 0) {
        const bool big = stream_rows > 0 && count >= kMinStreamRows;
        const int n = (int) std::min<int64_t>(count, big ? stream_rows : max_rows);
        if (!(big ? forward_stream(tokens, n, pos0, err) : forward_rows(tokens, n, pos0, false, err))) return false;
        tokens += n;
        pos0 += n;
        count -= n;
    }
    return true;
}

}  // namespace nemo
