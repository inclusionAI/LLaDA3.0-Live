// Diagnostic mode only. An evaluation callback inserts synchronization points.
// Never use these timings as an estimate of normal, fused decode latency.
#pragma once
#include "ggml.h"
#include <chrono>
#include <cstring>
#include <map>
#include <string>

struct DecodeTrace {
    using clock = std::chrono::steady_clock;
    struct Value { int calls = 0; double us = 0; };
    std::map<std::string, Value> totals;
    bool fine;
    bool active = false;
    clock::time_point start;
    explicit DecodeTrace(bool fine) : fine(fine) {}

    static const char * boundary(const char * name) {
        if (!std::strncmp(name, "kda_out-", 8)) return "KDA";
        if (!std::strncmp(name, "mla_out-", 8)) return "MLA";
        if (!std::strcmp(name, "l_out-0")) return "Dense";
        if (!std::strncmp(name, "l_out-", 6)) return "MoE + shared";
        if (!std::strcmp(name, "result_output")) return "Head";
        return nullptr;
    }
    static bool collect(ggml_tensor * node, bool ask, void * data) {
        auto & self = *static_cast<DecodeTrace *>(data);
        if (!self.active) return !ask;
        // Metadata-only nodes do not launch compute kernels.
        if (self.fine && (node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                          node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE ||
                          node->op == GGML_OP_NONE)) return !ask;
        const char * label = self.fine ? ggml_op_desc(node) : boundary(node->name);
        if (ask) return label != nullptr;
        if (label) {
            const auto now = clock::now();
            auto & v = self.totals[label];
            v.us += std::chrono::duration<double, std::micro>(now - self.start).count();
            ++v.calls;
            self.start = clock::now();
        }
        return true;
    }
};
