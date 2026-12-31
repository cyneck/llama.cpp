#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// Single-token host lookup only. Integer ns per expert and CPU dispatch cost.
struct q4_cost {
    uint64_t upload = 0, cpu = 0, dispatch = 0;
    uint64_t evaluated = 0, changed = 0;

    static q4_cost parse(const char * host, const char * spec) {
        if (!host || std::strcmp(host, "0") != 0 || !spec) {
            return {};
        }
        q4_cost out;
        for (auto field : {&out.upload, &out.cpu, &out.dispatch}) {
            if (*spec < '0' || *spec > '9') {
                return {};
            }
            do {
                *field = *field * 10 + (*spec++ - '0');
                if (*field > 1000000000) {
                    return {};
                }
            } while (*spec >= '0' && *spec <= '9');
            if (field != &out.dispatch && *spec++ != ',') {
                return {};
            }
        }
        return !*spec && out.upload && out.cpu ? out : q4_cost{};
    }

    static q4_cost environment() {
        return parse(std::getenv("LLAMA_MOE_CACHE_IN_GRAPH"), std::getenv("LLAMA_Q4_COST_NS"));
    }

    uint64_t estimate(size_t misses, size_t host) const {
        return std::max((misses-host)*upload, host ? dispatch + cpu*host : uint64_t(0));
    }

    size_t choose(size_t misses, size_t limit, int64_t tokens) {
        if (!upload || tokens != 1 || !limit || limit > misses || misses > 64) {
            return limit;
        }
        ++evaluated;
        size_t best = limit;
        uint64_t score = estimate(misses, best);
        for (size_t n = 0; n < limit; ++n) {
            const uint64_t candidate = estimate(misses, n);
            if (candidate < score) {
                best = n;
                score = candidate;
            }
        }
        changed += best != limit;
        return best;
    }
};
