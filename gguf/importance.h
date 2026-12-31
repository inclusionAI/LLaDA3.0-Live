// Calibration runs only during export. Accumulate E[x^2] separately for each expert.
#pragma once
#include "ggml-backend.h"
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct Importance {
    struct Entry {
        std::vector<double> sums;
        std::vector<int64_t> counts;
    };
    std::map<std::string, Entry> entries;
    std::vector<uint8_t> input, routes;
    bool ok = true;

    static bool collect(ggml_tensor * node, bool ask, void * data) {
        const bool moe = node->op == GGML_OP_MUL_MAT_ID;
        if (!moe && node->op != GGML_OP_MUL_MAT) return false;
        auto * w = node->src[0];
        auto * x = node->src[1];
        auto * ids = moe ? node->src[2] : nullptr;
        if (std::strncmp(w->name, "blk.", 4) || !std::strstr(w->name, ".weight") ||
            x->type != GGML_TYPE_F32 || x->ne[0] != w->ne[0] || x->nb[0] != sizeof(float) ||
            w->ne[3] != 1 || x->ne[3] != 1 || (!moe && w->ne[2] != x->ne[2])) return false;
        if (ask) return true;
        auto & self = *static_cast<Importance *>(data);
        const auto cols = x->ne[0], experts = w->ne[2];
        auto & e = self.entries[w->name];
        if (e.sums.empty()) {
            e.sums.resize(experts * cols);
            e.counts.resize(experts);
        }
        if (int64_t(e.sums.size()) != experts * cols ||
            (moe && (ids->type != GGML_TYPE_I32 || ids->ne[1] != x->ne[2]))) {
            self.ok = false;
            return false;
        }
        self.input.resize(ggml_nbytes(x));
        ggml_backend_tensor_get(x, self.input.data(), 0, self.input.size());
        if (moe) {
            self.routes.resize(ggml_nbytes(ids));
            ggml_backend_tensor_get(ids, self.routes.data(), 0, self.routes.size());
        }
        for (int64_t i = 0; i < (moe ? ids->ne[1] : x->ne[1]); ++i) {
            for (int64_t j = 0; j < (moe ? ids->ne[0] : experts); ++j) {
                int32_t expert = int32_t(j);
                if (moe) {
                    std::memcpy(&expert, self.routes.data() + i * ids->nb[1] + j * ids->nb[0], 4);
                    if (expert < 0 || expert >= experts) {
                        self.ok = false;
                        return false;
                    }
                }
                const size_t offset = moe ? i * x->nb[2] + j % x->ne[1] * x->nb[1] : i * x->nb[1] + j * x->nb[2];
                auto * values = reinterpret_cast<const float *>(self.input.data() + offset);
                auto * sums = e.sums.data() + expert * cols;
                ++e.counts[expert];
                for (int64_t k = 0; k < cols; ++k) sums[k] += double(values[k]) * values[k];
            }
        }
        return true;
    }
};
