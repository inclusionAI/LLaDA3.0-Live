// Stateful single-stream GGML graphs. Weights and recurrent tensors stay on the backend.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using T = ggml_tensor *;
using S = std::string;
constexpr auto F = GGML_TYPE_F32;
constexpr auto I = GGML_TYPE_I32;
thread_local S error;

struct Graph {
    ggml_backend_t device;
    ggml_context * ctx = ggml_init({32u << 20, nullptr, true});
    ggml_cgraph * g = ggml_new_graph_custom(ctx, 16384, false);
    ggml_gallocr_t alloc;
    std::map<S, T> inputs, outputs;
    std::vector<T> memory;
    std::vector<std::vector<float>> prefix;
    std::map<S, T> & weights;

    Graph(ggml_backend_t dev, std::map<S, T> & w)
        : device(dev), alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(dev))), weights(w) {}
    ~Graph() {
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
    }
    T param(const S & name) {
        auto i = weights.find(name);
        if (i == weights.end()) throw std::runtime_error("Missing " + name);
        return i->second;
    }
    T input(const S & name, int n, int m = 1, ggml_type type = F) {
        T x = ggml_new_tensor_2d(ctx, type, n, m);
        ggml_set_input(x);
        ggml_set_name(x, name.c_str());
        inputs.emplace(name, x);
        return x;
    }
    T state(int d, int n) {
        T x = ggml_new_tensor_2d(ctx, F, d, n);
        ggml_set_input(x);
        ggml_set_output(x);
        memory.push_back(x);
        return x;
    }
    void save(T old, T value) { ggml_build_forward_expand(g, ggml_cpy(ctx, value, old)); }
    void output(const S & name, T value) {
        ggml_set_output(value);
        ggml_build_forward_expand(g, value);
        outputs.emplace(name, value);
    }
    void reset() {
        for (auto x : memory)
            ggml_backend_tensor_memset(x, 0, 0, ggml_nbytes(x));
    }
    void snapshot(size_t count, bool restore) {
        if (!restore) prefix.resize(memory.size());
        if (prefix.size() != memory.size()) throw std::runtime_error("Missing speech prefix");
        for (size_t i = 0; i < memory.size(); ++i) {
            auto x = memory[i];
            size_t bytes = count * x->nb[1];
            if (!count || bytes > ggml_nbytes(x)) throw std::runtime_error("Invalid prefix size");
            auto offset = ggml_nbytes(x) - bytes;
            if (restore) {
                if (prefix[i].size() * sizeof(float) != bytes) throw std::runtime_error("Stale prefix");
                ggml_backend_tensor_set(x, prefix[i].data(), offset, bytes);
            } else {
                prefix[i].resize(bytes / sizeof(float));
                ggml_backend_tensor_get(x, prefix[i].data(), offset, bytes);
            }
        }
    }
    void finish() {
        const bool vulkan = S(ggml_backend_name(device)).rfind("Vulkan", 0) == 0;
        for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
            auto op = ggml_graph_node(g, i);
            if (vulkan && op->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(op, GGML_PREC_F32);
            if (!ggml_backend_supports_op(device, op))
                throw std::runtime_error(S(ggml_backend_name(device)) + " cannot run " + ggml_op_desc(op));
        }
        if (!ggml_gallocr_alloc_graph(alloc, g)) throw std::runtime_error("GGML workspace allocation failed");
        reset();
    }
    T flat(T x, int d) { return ggml_reshape_2d(ctx, x, d, ggml_nelements(x) / d); }
    T add(T x, T y) { return ggml_add(ctx, x, y); }
    T mul(T x, T y) { return ggml_mul(ctx, x, y); }
    T cat(T x, T y, int axis) { return ggml_concat(ctx, x, y, axis); }
    T gelu(T x) { return ggml_gelu_erf(ctx, x); }
    T slice(T x, int start, int n) { return ggml_view_2d(ctx, x, x->ne[0], n, x->nb[1], start * x->nb[1]); }
    T cols(T x, int i, int n) {
        return ggml_cont(ctx, ggml_view_2d(ctx, x, n, x->ne[1], x->nb[1], i * x->nb[0]));
    }
    T history(T x, int n) {
        T past = state(x->ne[0], n);
        T joined = cat(past, x, 1);
        save(past, slice(joined, x->ne[1], n));
        return joined;
    }
    T linear(T x, const S & p, bool bias = false) {
        T w = param(p + ".weight");
        if (x->ne[0] != w->ne[0]) throw std::runtime_error("Input width mismatch at " + p);
        T z = ggml_mul_mat(ctx, w, x);
        return bias ? add(z, param(p + ".bias")) : z;
    }
    T rms(T x, const S & p, float eps = 1e-6f) {
        return mul(ggml_rms_norm(ctx, x, eps), param(p + ".weight"));
    }
    T norm(T x, const S & p, float eps = 1e-5f) {
        return add(mul(ggml_norm(ctx, x, eps), param(p + ".weight")), param(p + ".bias"));
    }
    T gated(T z, const S & p, const S & suffix = "") {
        T gate = ggml_silu(ctx, linear(z, p + "gate" + suffix));
        return linear(mul(gate, linear(z, p + "up" + suffix)), p + "down" + suffix);
    }
    // [channel, time] -> [head_dim, time, heads]
    T heads(T a, int dim) {
        T b = ggml_reshape_3d(ctx, a, dim, a->ne[0] / dim, a->ne[1]);
        return ggml_cont(ctx, ggml_permute(ctx, b, 0, 2, 1, 3));
    }
    T attention(T q, T k, T v, T mask, int dim) {
        T scores = ggml_mul_mat(ctx, heads(k, dim), heads(q, dim));
        T prob = ggml_soft_max(ctx, add(ggml_scale(ctx, scores, 1.f / std::sqrt(float(dim))), mask));
        T values = ggml_cont(ctx, ggml_transpose(ctx, heads(v, dim)));
        T y = ggml_mul_mat(ctx, values, prob);
        return flat(ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3)), q->ne[0]);
    }
    T cached(T q, T k, T v, T pos, T mask, int dim, float theta, bool interleaved) {
        auto rotate = [&](T a) {
            T shaped = ggml_reshape_3d(ctx, a, dim, a->ne[0] / dim, 1);
            return flat(ggml_rope_ext(ctx, shaped, pos, nullptr, dim,
                                      interleaved ? GGML_ROPE_TYPE_NORMAL : GGML_ROPE_TYPE_NEOX, 0, theta, 1,
                                      0, 1, 0, 0),
                        a->ne[0]);
        };
        return attention(rotate(q), history(rotate(k), mask->ne[0] - 1), history(v, mask->ne[0] - 1), mask,
                         dim);
    }
    T block(T x, const S & p, T pos, T mask, bool wave = false) {
        int d = wave ? 64 : 128;
        float eps = wave ? 1e-5f : 1e-6f;
        S a = p + "self_attn.";
        T z = rms(x, p + "input_layernorm", eps);
        T q = linear(z, a + "q_proj"), k = linear(z, a + "k_proj"), v = linear(z, a + "v_proj");
        if (!wave) {
            q = flat(rms(flat(q, d), a + "q_norm"), 2048);
            k = flat(rms(flat(k, d), a + "k_norm"), 1024);
        }
        z = linear(cached(q, k, v, pos, mask, d, wave ? 1e4f : 1e6f, false), a + "o_proj");
        x = add(x, wave ? mul(z, param(p + "self_attn_layer_scale.scale")) : z);
        z = gated(rms(x, p + "post_attention_layernorm", eps), p + "mlp.", "_proj");
        return add(x, wave ? mul(z, param(p + "mlp_layer_scale.scale")) : z);
    }

    void audio() {
        S a = "audio_encoder.";
        T x = input("mel", 40, 128);
        for (int i = 1; i <= 3; ++i) {
            S p = a + "conv" + std::to_string(i);
            T w = param(p + ".weight");
            T patches = ggml_im2col(ctx, w, x, 2, 2, 1, 1, 1, 1, true, F);
            int width = patches->ne[1], height = patches->ne[2], d = patches->ne[0];
            T z = ggml_mul_mat(ctx, flat(w, d), flat(patches, d));
            z = gelu(add(z, param(p + ".bias")));
            z = ggml_reshape_3d(ctx, z, w->ne[3], width, height);
            x = ggml_cont(ctx, ggml_permute(ctx, z, 2, 0, 1, 3));
        }
        x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
        x = linear(flat(x, 16 * x->ne[1]), a + "conv_out");
        x = history(add(x, input("position", 1280, 5)), 40);
        T mask = input("mask", 45);
        for (int i = 0; i < 32; ++i) {
            S p = a + "layers." + std::to_string(i) + ".", b = p + "self_attn.";
            T z = norm(x, p + "self_attn_layer_norm");
            T y = attention(linear(z, b + "q_proj", true), linear(z, b + "k_proj", true),
                            linear(z, b + "v_proj", true), mask, 64);
            x = add(x, linear(y, b + "out_proj", true));
            z = linear(norm(x, p + "final_layer_norm"), p + "fc1", true);
            x = add(x, linear(gelu(z), p + "fc2", true));
        }
        x = norm(slice(x, 40, 5), a + "layer_norm");
        S p = "multi_modal_projector.projector.";
        output("vectors", linear(gelu(linear(x, p + "0", true)), p + "2", true));
    }

    void talk(int capacity, bool host_table) {
        // A full text table may exceed Vulkan's maxStorageBufferRange.
        T x = host_table ? input("text", param("text_projection.linear_fc1.weight")->ne[0])
                         : ggml_get_rows(ctx, param("model.text_embedding.weight"), input("id", 1, 1, I));
        x = linear(ggml_silu(ctx, linear(x, "text_projection.linear_fc1", true)),
                   "text_projection.linear_fc2", true);
        x = add(x, input("feedback", 2048));
        T mask = input("mask", capacity), pos = input("pos", 1, 1, I);
        for (int i = 0; i < 28; ++i)
            x = block(x, "model.layers." + std::to_string(i) + ".", pos, mask);
        x = rms(x, "model.norm");
        output("hidden", x);
        output("logits", linear(x, "codec_head"));
    }

    // All 15 residual codebooks execute in one graph, with no host sampling barrier.
    void temporal(int capacity, bool audit = false) {
        T h = linear(input("hidden", 2048), "mtp.hidden_projection");
        T mask = input("mask", capacity), pos = input("pos", 1, 1, I);
        T code = input("code", 1, 1, I), enabled = input("enabled", 1);
        T noise = audit ? nullptr : input("noise", 50, 15);
        T truth = audit ? input("targets", 15, 1, I) : nullptr;
        T feedback = ggml_get_rows(ctx, param("model.codec_embedding.weight"), code);
        T codes = code;
        for (int i = 0; i < 19; ++i) {
            int j = i - 4;
            S p = (i < 4 ? "mtp.shared." + std::to_string(i) : "mtp.residual." + std::to_string(j)) + ".";
            // This checkpoint routes all 16 codebooks to feedback, so detail is zero.
            T e = mul(ggml_get_rows(ctx, param(p + "embedding.weight"), code), enabled);
            h = add(h, linear(cat(rms(e, p + "e_norm"), rms(h, p + "h_norm"), 0), p + "merge"));
            S a = p + "attn.";
            T packed = linear(rms(h, p + "attn_norm"), a + "qkvg");
            T q = flat(rms(flat(cols(packed, 0, 2048), 128), a + "q_norm"), 2048);
            T k = flat(rms(flat(cols(packed, 2048, 1024), 128), a + "k_norm"), 1024);
            T v = cols(packed, 3072, 1024);
            T z = cached(q, k, v, pos, mask, 128, 1e6f, true);
            h = add(h, linear(mul(z, ggml_sigmoid(ctx, cols(packed, 4096, 2048))), a + "out"));
            h = add(h, gated(rms(h, p + "ffn_norm"), p));
            if (j < 0) continue;
            T y = linear(rms(h, p + "final_norm"), "mtp.heads." + std::to_string(j));
            if (audit) {
                // Hold each preceding code fixed for the numerical comparison.
                output("logits" + std::to_string(j), y);
                code = ggml_view_1d(ctx, truth, 1, j * sizeof(int32_t));
            } else {
                T top = ggml_argsort_top_k(ctx, y, 50);
                T vals = flat(ggml_get_rows(ctx, flat(y, 1), top), 50);
                T choice = ggml_argmax(ctx, add(ggml_scale(ctx, vals, 1.f / 0.7f), slice(noise, j, 1)));
                code = ggml_get_rows(ctx, flat(ggml_cont(ctx, top), 1), choice);
            }
            codes = cat(codes, code, 0);
            feedback =
                add(feedback,
                    ggml_get_rows(ctx, param("feedback.embeddings." + std::to_string(j) + ".weight"), code));
        }
        output("codes", codes);
        output("feedback", feedback);
    }

    T snake(T x, const S & p) {
        T y = ggml_sin(ctx, mul(x, param(p + ".alpha")));
        return add(x, mul(ggml_sqr(ctx, y), param(p + ".beta")));
    }
    T conv(T x, const S & p, int dilation = 1, bool depth = false) {
        T w = param(p + ".weight");
        int d = x->ne[0], n = x->ne[1], taps = depth ? w->ne[1] : w->ne[0] / d;
        if (taps == 1) return linear(x, p, true);
        T joined = history(x, (taps - 1) * dilation);
        T result = nullptr;
        for (int i = 0; i < taps; ++i) {
            T part = slice(joined, i * dilation, n);
            if (depth) {
                T z = mul(part, slice(w, i, 1));
                result = i == 0 ? z : add(result, z);
            } else {
                result = i == 0 ? part : cat(result, part, 0);
            }
        }
        return depth ? add(result, param(p + ".bias")) : linear(result, p, true);
    }
    // A transposed convolution with kernel width 2*stride has two sets of phases.
    // Shift the second set by one source sample and save its final overlap.
    T up(T x, const S & p, int rate, bool overlap) {
        T bias = param(p + ".bias");
        int d = bias->ne[0], n = x->ne[1];
        T z = linear(x, p);
        if (overlap) {
            int half = rate * d;
            T a = cols(z, 0, half), b = cols(z, half, half);
            z = add(a, slice(history(b, 1), 0, n));
        }
        return add(flat(z, d), bias);
    }
    void wave() {
        T ids = input("ids", 16, 1, I);
        T first = ggml_get_rows(ctx, param("rvq_first"), ggml_view_1d(ctx, ids, 1, 0));
        T rest = ggml_get_rows(ctx, param("rvq_rest"), ggml_view_1d(ctx, ids, 15, sizeof(int32_t)));
        rest = ggml_cont(ctx,
                         ggml_transpose(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, rest)))));
        T x = add(linear(first, "quantizer.rvq_first.output_proj"),
                  linear(rest, "quantizer.rvq_rest.output_proj"));
        x = linear(conv(x, "pre_conv.conv"), "pre_transformer.input_proj", true);
        T mask = input("mask", 72), pos = input("pos", 1, 1, I);
        for (int i = 0; i < 8; ++i)
            x = block(x, "pre_transformer.layers." + std::to_string(i) + ".", pos, mask, true);
        x = linear(rms(x, "pre_transformer.norm", 1e-5f), "pre_transformer.output_proj", true);
        for (int i = 0; i < 2; ++i) {
            S p = "upsample." + std::to_string(i) + ".";
            x = up(x, p + "0.conv", 2, false);
            p += "1.";
            T z = norm(conv(x, p + "dwconv.conv", 1, true), p + "norm", 1e-6f);
            z = linear(gelu(linear(z, p + "pwconv1", true)), p + "pwconv2", true);
            x = add(x, mul(z, param(p + "gamma")));
        }
        x = conv(x, "decoder.0.conv");
        int i = 0;
        for (int rate : {8, 5, 4, 3}) {
            S p = "decoder." + std::to_string(++i) + ".block.";
            x = up(snake(x, p + "0"), p + "1.conv", rate, true);
            int j = 1;
            for (int dilation : {1, 3, 9}) {
                S r = p + std::to_string(++j) + ".";
                T z = conv(snake(x, r + "act1"), r + "conv1.conv", dilation);
                x = add(x, conv(snake(z, r + "act2"), r + "conv2.conv"));
            }
        }
        output("pcm", ggml_clamp(ctx, conv(snake(x, "decoder.5"), "decoder.6.conv"), -1, 1));
    }
};

struct Model {
    ggml_backend_t device = nullptr;
    ggml_context * params = ggml_init({8u << 20, nullptr, true});
    ggml_backend_buffer_t buf = nullptr;
    std::map<S, T> weights;
    std::map<S, std::unique_ptr<Graph>> graphs;
    ~Model() {
        graphs.clear();
        if (buf) ggml_backend_buffer_free(buf);
        ggml_free(params);
        if (device) ggml_backend_free(device);
    }
};
} // namespace

#define TRY_API try
#define END_API                                                                                              \
    catch (const std::exception & e) {                                                                       \
        error = e.what();                                                                                    \
        return -1;                                                                                           \
    }                                                                                                        \
    return 0

extern "C" {
const char * speech_error() { return error.c_str(); }
Model * speech_new(const char * backend, int threads) {
    auto m = std::make_unique<Model>();
    if (S(backend) == "auto") backend = ggml_backend_dev_by_name("CUDA0") ? "CUDA0" : "cpu";
    if (S(backend) == "cpu") {
        m->device = ggml_backend_cpu_init();
        if (m->device) ggml_backend_cpu_set_n_threads(m->device, threads);
    } else {
        m->device = ggml_backend_init_by_name(backend, nullptr);
    }
    if (!m->device) {
        error = S("Backend unavailable: ") + backend;
        return nullptr;
    }
    return m.release();
}
void speech_free(Model * m) { delete m; }
int speech_weight(Model * m, const char * key, int type, const int64_t * ne, void * data, size_t bytes) {
    TRY_API {
        if (!data) {
            if (m->buf || m->weights.count(key)) throw std::runtime_error("Invalid weight registration");
            m->weights[key] = ggml_new_tensor(m->params, ggml_type(type), 4, ne);
        } else {
            if (!m->buf) {
                m->buf = ggml_backend_alloc_ctx_tensors(m->params, m->device);
                if (!m->buf) throw std::runtime_error("GGML weight allocation failed");
                ggml_backend_buffer_set_usage(m->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
            auto x = m->weights.at(key);
            if (ggml_nbytes(x) != bytes) throw std::runtime_error(S("Invalid weight size: ") + key);
            ggml_backend_tensor_set(x, data, 0, bytes);
        }
    }
    END_API;
}
int speech_build(Model * m, const char * name, int capacity) {
    TRY_API {
        auto graph = std::make_unique<Graph>(m->device, m->weights);
        S kind = name;
        if (kind == "audio") graph->audio();
        else if (kind == "talk" || kind == "talk_host") {
            graph->talk(capacity, kind == "talk_host");
            kind = "talk";
        } else if (kind == "mtp") graph->temporal(capacity);
        else if (kind == "audit") {
            graph->temporal(capacity, true);
            kind = "mtp";
        } else if (kind == "wave") graph->wave();
        else throw std::runtime_error("Invalid graph");
        graph->finish();
        m->graphs[kind] = std::move(graph);
    }
    END_API;
}
int speech_io(Model * m, const char * name, const char * key, void * data, size_t bytes, bool read) {
    TRY_API {
        auto & graph = *m->graphs.at(name);
        T x = (read ? graph.outputs : graph.inputs).at(key);
        if (!data || bytes != ggml_nbytes(x))
            throw std::runtime_error(S("Invalid input/output size: ") + key);
        if (read) ggml_backend_tensor_get(x, data, 0, bytes);
        else ggml_backend_tensor_set(x, data, 0, bytes);
    }
    END_API;
}
int speech_prefix(Model * m, int count, bool restore) {
    TRY_API {
        for (const char * name : {"talk", "mtp"})
            m->graphs.at(name)->snapshot(count, restore);
    }
    END_API;
}
int speech_run(Model * m, const char * name, bool reset) {
    TRY_API {
        auto & graph = *m->graphs.at(name);
        if (reset) graph.reset();
        else if (ggml_backend_graph_compute(m->device, graph.g) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("GGML computation failed");
    }
    END_API;
}
}
