#pragma once

#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

// Shared buffers are accessible on the host after the preceding command buffers complete.
static bool metal_cache_supports(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (!id || !ggml_is_contiguous(op)) {
        return false;
    }
    for (auto * src : op->src) {
        if (src && !ggml_is_contiguous(src)) {
            return false;
        }
    }
    const auto * p = op->op_params + GGML_INTERNAL_OP_PARAMS;
    const auto & s = op->src;
    if (!s[0] || !s[1]) {
        return false;
    }
    if (!strcmp(id, "ggml_internal_cache_fill")) {
        return op->type == GGML_TYPE_I32 && op->ne[1] >= 2 && p[2] >= 1 && p[2] <= 3;
    }
    if (!strcmp(id, "ggml_internal_host_call")) {
        return op->type == GGML_TYPE_I32 && ggml_nelements(op) == 1 && s[0]->type == GGML_TYPE_I32;
    }
    if (!strcmp(id, "ggml_internal_host_add")) {
        return op->type == GGML_TYPE_F32 && s[1]->type == GGML_TYPE_I32 &&
            (!s[2] || (s[2]->type == GGML_TYPE_I32 && ggml_nelements(s[2]) == ggml_nrows(op)));
    }
    const bool assign = !strcmp(id, "ggml_internal_cache_assign");
    if (!assign && strcmp(id, "ggml_internal_cache_book")) {
        return false;
    }
    auto * state = s[assign ? 2 : 0];
    auto * heat = s[assign ? 3 : 2];
    auto * last = s[assign ? 4 : 3];
    auto * clock = s[assign ? 5 : 4];
    auto * decay = s[assign ? 6 : 5];
    if (!state || !heat || !last || !clock || !decay || p[0] < 0 || p[0] >= heat->ne[1] ||
            p[1] <= 0 || p[2] <= 0 || p[2] > 32 || state->type != GGML_TYPE_I32 || heat->type != GGML_TYPE_F32 ||
            last->type != GGML_TYPE_I64 || !ggml_are_same_shape(heat, last) || clock->type != GGML_TYPE_I64 ||
            ggml_nelements(clock) != heat->ne[1] + 2 || decay->type != GGML_TYPE_F32 || ggml_nelements(decay) <= p[2]) {
        return false;
    }
    const int64_t n = assign ? ggml_nelements(s[0]) : s[1]->ne[0];
    const int64_t capacity = std::min(n, heat->ne[0]);
    return n > 0 && capacity <= p[1] && ggml_nelements(state) >= 4LL*p[1] + 2*p[2] + 4 + 2*capacity &&
        op->type == GGML_TYPE_I32 && s[0]->type == GGML_TYPE_I32 && s[1]->type == GGML_TYPE_I32 &&
        (!assign || (ggml_are_same_shape(s[1], heat) && op->ne[0] == n && op->ne[1] == (s[7] ? 5 : 4) &&
            (!s[7] || (s[7]->type == GGML_TYPE_I32 && ggml_nelements(s[7]) == heat->ne[1] && p[4] >= 0 && p[4] <= 64))));
}

static bool metal_cache_native(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (!strcmp(id, "ggml_internal_cache_assign")) {
        return !op->src[7] && op->src[1]->ne[0] <= 1024;
    }
    if (!strcmp(id, "ggml_internal_cache_book")) {
        return true;
    }
    if (!strcmp(id, "ggml_internal_cache_fill")) {
        const auto * p = op->op_params + GGML_INTERNAL_OP_PARAMS;
        const size_t bytes = op->src[1]->nb[p[2]];
        return p[3] > 0 && bytes % 4 == 0 && bytes <= (1ull << 30)/p[3] && !(p[0] & 3);
    }
    return false;
}

static void metal_cache_compute(ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    auto & s = op->src;
    auto * p = op->op_params + GGML_INTERNAL_OP_PARAMS;
    auto * out = (int32_t *) op->data;
    auto * ids = (int32_t *) s[0]->data;
    uintptr_t addr[3];
    memcpy(addr, p, sizeof(addr));
    auto * host = (uint8_t *) addr[0];
    if (!strcmp(id, "ggml_internal_cache_fill")) {
        const size_t bytes = s[1]->nb[p[2]];
        for (int i = 0; i < op->ne[0]; ++i) {
            const int row = ids[op->ne[0] + i];
            if (row >= 0) {
                GGML_ASSERT(host && ids[i] >= 0 && ids[i] < s[1]->ne[p[2]]);
                memcpy((uint8_t *) s[1]->data + ids[i]*bytes, host + row*bytes, bytes);
            }
        }
        return;
    }
    if (!strcmp(id, "ggml_internal_host_call")) {
        *out = std::count_if(ids, ids + ggml_nelements(s[0]), [](int i) { return i >= 0; });
        memcpy(host, out, sizeof(*out));
        if (*out) {
            size_t off = 64;
            for (auto * arg : s) {
                if (!arg) {
                    break;
                }
                memcpy(host + off, arg->data, ggml_nbytes(arg));
                off += GGML_PAD(ggml_nbytes(arg), 64);
            }
        }
        ((void (*)(void *)) addr[1])((void *) addr[2]);
        return;
    }
    if (!strcmp(id, "ggml_internal_host_add")) {
        if (*(int32_t *) s[1]->data) {
            for (int64_t r = 0; r < ggml_nrows(op); ++r) {
                if (!s[2] || ((int32_t *) s[2]->data)[r] >= 0) {
                    for (int64_t i = r*op->ne[0]; i < (r + 1)*op->ne[0]; ++i) {
                        ((float *) op->data)[i] += ((float *) host)[i];
                    }
                }
            }
        }
        return;
    }

    const bool assign = !strcmp(id, "ggml_internal_cache_assign");
    const int il = p[0], slots = p[1], classes = p[2];
    auto * heat = s[assign ? 3 : 2];
    const int experts = heat->ne[0], layers = heat->ne[1], base = il*experts;
    auto * crf = (float *) heat->data;
    auto * last = (int64_t *) s[assign ? 4 : 3]->data;
    auto * clock = (int64_t *) s[assign ? 5 : 4]->data;
    auto * table = s[assign ? 6 : 5];
    auto * decay = (float *) table->data;
    const int limit = ggml_nelements(table) - classes;
    auto * key = (int32_t *) s[assign ? 2 : 0]->data;
    auto * prev = key + slots;
    auto * next = prev + slots;
    auto * cls = next + slots;
    auto * head = cls + slots;
    auto * tail = head + classes;
    auto * filled = tail + classes;
    auto * log = filled + 1;
    auto update = [&](int e) {
        const auto age = clock[il] - last[base + e];
        crf[base + e] = std::fma(crf[base + e], age >= 0 && age < limit ? decay[age] : 0.0f, 1.0f);
        last[base + e] = clock[il];
    };
    auto promote = [&](int v) {
        int c = 0;
        while (c + 1 < classes && crf[key[v]] >= decay[limit + c + 1]) {
            ++c;
        }
        (prev[v] < 0 ? head[cls[v]] : next[prev[v]]) = next[v];
        (next[v] < 0 ? tail[cls[v]] : prev[next[v]]) = prev[v];
        prev[v] = tail[c];
        next[v] = -1;
        (tail[c] < 0 ? head[c] : next[tail[c]]) = v;
        tail[c] = v;
        cls[v] = c;
    };
    if (!assign) {
        for (int i = 0; i < log[0] + log[1]; ++i) {
            if (i < log[0]) {
                update(log[3 + 2*i]);
            }
            promote(log[4 + 2*i]);
        }
        clock[il] += log[2];
        clock[layers] += log[0];
        clock[layers + 1] += log[1];
        std::fill_n(log, 3, 0);
        return;
    }

    auto * map = (int32_t *) s[1]->data;
    const int n = op->ne[0], used = s[0]->ne[0];
    std::vector<int> first(experts, -1), zero(experts, -1), misses;
    std::fill_n(out, ggml_nelements(op), -1);
    log[2] = n/used;
    for (int i = 0; i < n; ++i) {
        const int e = ids[i];
        GGML_ASSERT(e >= 0 && e < experts);
        if (first[e] != -1) {
            continue;
        }
        first[e] = i;
        if (map[base + e] < 0) {
            update(e);
            misses.push_back(e);
        } else {
            log[3 + 2*log[0]] = e;
            log[4 + 2*log[0]++] = map[base + e];
        }
    }
    if (s[7]) {
        auto & carry = ((int32_t *) s[7]->data)[il];
        const uint64_t sum = carry + misses.size()*(*filled == slots ? p[3] : 0);
        carry = sum & 65535;
        size_t keep = std::min<size_t>(sum >> 16, misses.size());
        std::stable_sort(misses.begin(), misses.end(), [&](int a, int b) {
            return crf[base + a] == crf[base + b] ? a < b : crf[base + a] < crf[base + b];
        });
        std::vector<uint64_t> taken(log[2]);
        for (size_t j = 0; j < keep;) {
            const int e = misses[j];
            uint64_t mask = 0;
            for (int i = 0; i < n; ++i) {
                if (ids[i] == e) {
                    mask |= taken[i/used];
                }
            }
            int z = 0;
            while (z < p[4] && (mask >> z & 1)) {
                ++z;
            }
            if (z == p[4]) {
                std::swap(misses[j], misses[--keep]);
                continue;
            }
            zero[e] = slots + z;
            for (int i = 0; i < n; ++i) {
                if (ids[i] == e) {
                    taken[i/used] |= uint64_t(1) << z;
                }
            }
            ++j;
        }
        misses.erase(misses.begin(), misses.begin() + keep);
    }
    std::sort(misses.begin(), misses.end());
    for (int e : misses) {
        int victim = -1;
        uint64_t best = 0;
        for (int c = 0; c < classes; ++c) {
            int v = head[c];
            while (v >= 0 && key[v] >= base && key[v] < base + experts && first[key[v] - base] >= 0) {
                v = next[v];
            }
            if (v < 0) {
                continue;
            }
            if (key[v] < 0) {
                victim = v;
                break;
            }
            const uint64_t score = uint64_t(clock[key[v]/experts] - last[key[v]]) << (classes - 1 - c);
            if (victim < 0 || score > best) {
                best = score;
                victim = v;
            }
        }
        GGML_ASSERT(victim >= 0);
        if (key[victim] < 0) {
            ++*filled;
        } else {
            map[key[victim]] = -1;
        }
        key[victim] = base + e;
        map[base + e] = victim;
        promote(victim);
        const int j = log[0] + log[1]++;
        log[3 + 2*j] = e;
        log[4 + 2*j] = victim;
        out[n + first[e]] = e;
    }
    for (int i = 0; i < n; ++i) {
        const int e = ids[i];
        if (zero[e] >= 0) {
            out[i] = zero[e];
            out[4*n + i] = e;
        } else {
            out[i] = map[base + e];
            out[(out[n + first[e]] < 0 ? 2 : 3)*n + i] = out[i];
        }
    }
}
