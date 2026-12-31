// Small C ABI for the upstream llama.cpp model and context APIs.
#include "llama.h"
#include "ggml-cpu.h"
#include "importance.h"
#include "trace.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <limits>
#include <vector>
#if defined(__APPLE__) && !defined(_OPENMP)
#include <dispatch/dispatch.h>
#endif

namespace {
void initialize() {
    static std::once_flag once;
    std::call_once(once, llama_backend_init);
}
struct Session {
    llama_context * ctx;
    llama_batch_ext * batch;
    int32_t past = 0;
    llama_sampler * sampler = nullptr;
    ~Session() {
        if (batch) llama_batch_ext_free(batch);
        llama_free(ctx);
        if (sampler) llama_sampler_free(sampler);
    }
};
} // namespace

extern "C" {
// ggml supplies the weight-specific dot kernel and its matching activation format.
int live_linear(int type, const uint8_t * weights, const float * x, float * y,
                int rows, int cols, int stride, int batch, int threads) {
    if (type != GGML_TYPE_Q4_0 && type != GGML_TYPE_Q5_0 && type != GGML_TYPE_Q8_0) return -1;
    if (rows <= 0 || cols <= 0 || cols % 32 || batch <= 0 || threads <= 0) return -1;
    const auto kind = static_cast<ggml_type>(type);
    if (stride != int(ggml_row_size(kind, cols))) return -1;
    static std::once_flag once;
    std::call_once(once, ggml_cpu_init);
    const auto * ops = ggml_get_type_traits_cpu(kind);
    const auto * input = ggml_get_type_traits_cpu(ops->vec_dot_type);
    if (!ops->vec_dot || !input->from_float) return -2;
    const size_t size = ggml_row_size(ops->vec_dot_type, cols);
    std::vector<uint8_t> packed(batch * size);
    for (int i = 0; i < batch; ++i) {
        input->from_float(x + i * cols, packed.data() + i * size, cols);
    }
    const auto dot = [&](int r) {
        for (int i = 0; i < batch; ++i) {
            ops->vec_dot(cols, y + i * rows + r, 0, weights + size_t(r) * stride, 0,
                         packed.data() + i * size, 0, 1);
        }
    };
#if defined(__APPLE__) && !defined(_OPENMP)
    // Apple Clang ships without OpenMP. Dispatch contiguous row ranges.
    struct Work { decltype(dot) * fn; int rows, parts; };
    Work work{&dot, rows, std::min(threads, rows)};
    dispatch_apply_f(work.parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     &work, [](void * opaque, size_t part) {
        auto & w = *static_cast<Work *>(opaque);
        const int end = int((part + 1) * w.rows / w.parts);
        for (int r = int(part * w.rows / w.parts); r < end; ++r) (*w.fn)(r);
    });
#else
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(static)
#endif
    for (int r = 0; r < rows; ++r) dot(r);
#endif
    return 0;
}

int live_quantize(const char * src, const char * dst, int ftype, int threads,
                  const llama_model_imatrix_data * importance) {
    initialize();
    auto p = llama_model_quantize_default_params();
    p.nthread = threads;
    p.imatrix = importance;
    p.ftype = static_cast<llama_ftype>(ftype);
    p.output_tensor_type = GGML_TYPE_Q8_0;
    p.token_embedding_type = GGML_TYPE_Q8_0;
    const llama_model_tensor_override rules[] = {
        {R"(.*\.ffn_gate_inp\.weight)", GGML_TYPE_F32},
        {R"(.*\.(attn_gate|ssm_beta|ssm_f_a|ssm_g_a)\.weight)", GGML_TYPE_Q8_0},
        {nullptr, GGML_TYPE_COUNT},
    };
    p.tt_overrides = rules;
    return llama_model_quantize(src, dst, &p);
}

const char * live_device(size_t index, bool description) {
    initialize();
    if (index >= ggml_backend_dev_count()) return nullptr;
    auto * dev = ggml_backend_dev_get(index);
    return description ? ggml_backend_dev_description(dev) : ggml_backend_dev_name(dev);
}

bool live_memory(const char * name, size_t * available, size_t * total) {
    initialize();
    auto * dev = ggml_backend_dev_by_name(name);
    if (!dev) return false;
    ggml_backend_dev_memory(dev, available, total);
    return true;
}

llama_model * live_load(const char * path, int gpu_layers, const char * device) {
    initialize();
    auto p = llama_model_default_params();
    ggml_backend_dev_t devices[2] = {};
    if (device || gpu_layers == 0) {
        if (device && gpu_layers && std::strcmp(device, "cpu")) {
            devices[0] = ggml_backend_dev_by_name(device);
            if (!devices[0]) return nullptr;
        } else {
            gpu_layers = 0;
        }
        p.devices = devices;
    }
    p.n_gpu_layers = gpu_layers;
    // Repacked CPU weights cannot service the batched MLA value projection.
    p.use_extra_bufts = false;
    auto * m = llama_model_load_from_file(path, p);
    if (!m) return nullptr;
    char arch[64] = {};
    llama_model_meta_val_str(m, "general.architecture", arch, sizeof(arch));
    char valid[32] = {};
    llama_model_meta_val_str(m, "llada_live.valid_vocab_size", valid, sizeof(valid));
    if (std::strcmp(valid, "157215") || std::strcmp(arch, "bailingmoe3") || llama_model_n_embd(m) != 1536 ||
        llama_vocab_n_tokens(llama_model_get_vocab(m)) != 157248) {
        llama_model_free(m);
        return nullptr;
    }
    return m;
}
void live_free(llama_model * m) { llama_model_free(m); }

Importance * live_new_stats() { return new Importance; }
void live_free_stats(Importance * stats) { delete stats; }
int live_read_stats(Importance * stats, void (*save)(const char *, const double *, const int64_t *, int, int)) {
    if (!stats->ok || stats->entries.empty()) return -1;
    for (const auto & [name, e] : stats->entries) {
        save(name.c_str(), e.sums.data(), e.counts.data(), e.counts.size(), e.sums.size() / e.counts.size());
    }
    return 0;
}

Session * live_context(llama_model * m, int capacity, int threads, Importance * stats, bool greedy, DecodeTrace * trace) {
    auto p = llama_context_default_params();
    if (stats) {
        p.cb_eval = Importance::collect;
        p.cb_eval_user_data = stats;
    }
    if (trace) {
        p.cb_eval = DecodeTrace::collect;
        p.cb_eval_user_data = trace;
    }
    p.n_ctx = capacity;
    p.n_batch = p.n_ubatch = 256;
    p.n_threads = p.n_threads_batch = threads;
    llama_sampler_seq_config seq{};
    if (greedy) {
        // Every mixed batch predicts just the next token.
        p.n_outputs_max = p.n_outputs_max_per_seq = 1;
        seq.sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
        std::vector<llama_logit_bias> blocked = {{156894, -std::numeric_limits<float>::infinity()}};
        for (int i=157215; i<157248; ++i) blocked.push_back({i, -std::numeric_limits<float>::infinity()});
        llama_sampler_chain_add(seq.sampler, llama_sampler_init_logit_bias(157248, blocked.size(), blocked.data()));
        llama_sampler_chain_add(seq.sampler, llama_sampler_init_greedy());
        p.samplers = &seq;
        p.n_samplers = 1;
    }
    auto * ctx = llama_init_from_model(m, p);
    if (!ctx) { if (seq.sampler) llama_sampler_free(seq.sampler); return nullptr; }
    auto session = std::unique_ptr<Session>(new Session{ctx, llama_batch_ext_init(ctx)});
    session->sampler = seq.sampler;
    if (!session->batch) return nullptr;
    return session.release();
}
Session * live_start(llama_model * m, int capacity, int threads, Importance * stats) {
    return live_context(m, capacity, threads, stats, false, nullptr);
}
DecodeTrace * live_trace_new(bool fine) { return new DecodeTrace(fine); }
void live_trace_free(DecodeTrace * trace) { delete trace; }
void live_trace_begin(DecodeTrace * trace) {
    trace->active = true;
    trace->start = DecodeTrace::clock::now();
}
void live_trace_read(DecodeTrace * trace, void (*emit)(const char *, int, double)) {
    trace->active = false;
    for (const auto & item : trace->totals)
        emit(item.first.c_str(), item.second.calls, item.second.us);
}
void live_sync(Session * s) { llama_synchronize(s->ctx); }
void live_end(Session * s) { delete s; }

// audio_offset selects the five placeholder rows replaced by audio embeddings.
int live_eval_batch(Session * s, const int32_t * tokens, const float * vectors, int n, int audio_offset, float * logits) {
    if (!s || n <= 0 || n > int(llama_n_ctx(s->ctx)) - s->past) return -1;
    if (!tokens && (!vectors || n != 5)) return -1;
    if (vectors && (audio_offset < 0 || audio_offset > n - 5)) return -1;
    for (int start = 0; start < n; start += 256) {
        llama_batch_ext_clear(s->batch);
        const int count = std::min(256, n - start);
        for (int i = 0; i < count; ++i) {
            const int j = start + i;
            const int row = j - audio_offset;
            const int idx = vectors && row >= 0 && row < 5
                ? llama_batch_ext_add_embd(s->batch, 0, {vectors + row * 1536, 1, 1536})
                : llama_batch_ext_add_token(s->batch, 0, tokens[j]);
            const llama_pos pos = s->past + i;
            if (idx < 0 || !llama_batch_ext_set_pos(s->batch, idx, &pos)) return -2;
        }
        if (!llama_batch_ext_set_output_logits(s->batch, count - 1, true)) return -3;
        if (llama_process(s->ctx, LLAMA_PROCESS_TYPE_DECODE, s->batch)) return -4;
        s->past += count;
    }
    if (!logits) return 0;
    const auto * scores = llama_get_logits_ith(s->ctx, -1);
    if (!scores) return -5;
    std::copy_n(scores, 157215, logits);
    return 0;
}

// Return only a sampled ID when llama.cpp can sample on the backend.
// Missing backend sampler support still uses the exact same masked vocabulary.
int live_next(Session * s, const int32_t * ids, const float * audio, int n, int offset) {
    if (!s || !s->sampler || live_eval_batch(s, ids, audio, n, offset, nullptr)) return -1;
    int token = llama_get_sampled_token_ith(s->ctx, -1);
    if (token == LLAMA_TOKEN_NULL) {
        auto * x = llama_get_logits_ith(s->ctx,-1);
        if (!x) return -2;
        x[156894] = -std::numeric_limits<float>::infinity();
        token = std::max_element(x,x+157215)-x;
    }
    return token >= 0 && token < 157215 && token != 156894 ? token : -3;
}
}
