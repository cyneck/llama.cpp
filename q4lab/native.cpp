// Standalone Linux test only. Link with section GC, never into libllama.
#include "../src/llama-moe-cache.cpp"
#include <cassert>
#include <iostream>

int main() {
    q4_observer obs;
    obs.downloaded(1, 2, 3, 64);
    obs.downloaded(2, 1, 0, 64);
    struct counters { size_t hits, misses, cpu, bytes; };
    counters small{5, 8, 4, 256}, large{0, 1, 0, 64};
    int calls = 0;
    obs.report(small, large, [&](const char *, size_t h, size_t m, size_t c, size_t b) {
        counters expected[] = {{3,6,3,192}, {2,2,1,64}, large};
        auto x = expected[calls++];
        assert(x.hits == h && x.misses == m && x.cpu == c && x.bytes == b);
    });
    assert(calls == (obs.active ? 3 : 0));
    std::cerr << "observer rows " << calls << "\n";
    moe_cache_lru cache;
    cache.init(2, 8, 4);
    int32_t maps[2][8];
    for (int i=0; i<2; ++i) {
        std::fill_n(maps[i], 8, 4);
        cache.slot_map[i] = maps[i];
    }
    std::vector<moe_cache_lru::fill> fills, cpu;
    size_t hits;
    int layer, a, b, carry[2] = {};
    while (std::cin >> layer >> a >> b) {
        assert(layer>=0 && layer<2 && a>=0 && a<8 && b>=0 && b<8);
        const int32_t ids[] = {a,b};
        auto share = [&](size_t n) {
            carry[layer] += cache.n_filled == 4 ? int(n) : 0;
            int part = carry[layer]/2;
            carry[layer] %= 2;
            return size_t(part);
        };
        bool ok = cache.plan(layer, ids, 2, 1, 2, 2, share, fills, cpu, hits);
        assert(ok && hits + fills.size() + cpu.size() == size_t(1+(a!=b)));
        std::cout << hits << ' ' << fills.size() << ' ' << cpu.size() << '\n';
    }
}
