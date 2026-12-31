#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>

// Aggregate only at existing device state downloads. No backend or tensor references.
struct q4_observer {
    static bool enabled() {
        const char * v = std::getenv("LLAMA_Q4_STATS");
        return v && std::strcmp(v, "1") == 0;
    }

    const bool active = enabled();
    size_t hits = 0, misses = 0, cpu = 0, bytes = 0;

    void downloaded(size_t h, size_t copied, size_t host, size_t payload) {
        if (active) {
            hits += h;
            misses += copied + host;
            cpu += host;
            bytes += copied * payload;
        }
    }

    template<class Stats, class Emit>
    void report(const Stats & small, const Stats & large, Emit emit) const {
        if (active) {
            emit("graph", hits, misses, cpu, bytes);
            emit("host_small", small.hits-hits, small.misses-misses, small.cpu-cpu, small.bytes-bytes);
            emit("host_large", large.hits, large.misses, large.cpu, large.bytes);
        }
    }
};
