// CPU-only test translation unit. Discard unused sections at link time.
#include "../src/llama-moe-cache.cpp"
#include <cassert>
#include <iostream>
#include <set>

int main() {
    for (const char * bad : {"", "1", "0,1,0", "1,0,0", "1,-1,0", "1,2,", "1,2,3x", "1000000001,1,0"}) {
        assert(!q4_cost::parse("0", bad).upload);
    }
    assert(!q4_cost::parse(nullptr, "1,2,0").upload);
    assert(!q4_cost::parse("1", "1,2,0").upload);
    auto cost = q4_cost::environment();
    auto trial = q4_cost::parse("0", "10,15,0");
    assert(trial.choose(1,1,1)==0 && trial.choose(2,1,1)==1);
    assert(trial.choose(1,1,2)==1 && trial.choose(65,65,1)==65);
    assert(q4_cost::parse("0","10,10,0").choose(1,1,1)==1);
    for (size_t m=0; m<=64; ++m) {
        for (size_t cap=0; cap<=m; ++cap) {
            size_t n = trial.choose(m,cap,1);
            assert(n<=cap);
            for (size_t i=0; i<=cap; ++i) {
                assert(trial.estimate(m,n)<=trial.estimate(m,i));
            }
        }
    }
    int layers, experts, slots, k;
    if (!(std::cin >> layers >> experts >> slots >> k) || layers<1 || layers>64 ||
        experts<1 || experts>256 || k<1 || k>64 || k>slots || slots>layers*experts) {
        return 2;
    }
    moe_cache_lru cache;
    cache.init(layers,experts,slots);
    std::vector<std::vector<int32_t>> maps(layers,std::vector<int32_t>(experts,slots));
    std::vector<uint32_t> carry(layers);
    for (int il=0; il<layers; ++il) {
        cache.slot_map[il] = maps[il].data();
    }
    std::vector<moe_cache_lru::fill> fills, cpu;
    std::vector<int32_t> ids(k);
    int il;
    while (std::cin >> il) {
        if (il<0 || il>=layers) {
            return 3;
        }
        for (int32_t & e : ids) {
            if (!(std::cin>>e) || e<0 || e>=experts) {
                return 4;
            }
        }
        const auto original = ids;
        const std::set<int> selected(ids.begin(),ids.end());
        size_t expected = 0, hits = 0;
        for (int e : selected) {
            expected += maps[il][e]<slots;
        }
        auto choose = [&](size_t misses) {
            const uint32_t share = cache.n_filled==slots ? 32768 : 0;
            uint64_t acc = carry[il]+misses*share;
            carry[il] = acc & 0xffff;
            return cost.choose(misses,acc>>16,1);
        };
        bool ok = cache.plan(il,ids.data(),ids.size(),1,k,k,choose,fills,cpu,hits);
        assert(ok && ids==original && hits==expected && hits+fills.size()+cpu.size()==selected.size());
        std::set<int> occupied, on_cpu;
        for (auto f : cpu) {
            assert(selected.count(f.expert) && maps[il][f.expert]==f.slot && f.slot>=slots && f.slot<slots+k);
            assert(on_cpu.insert(f.expert).second);
        }
        for (auto f : fills) {
            assert(selected.count(f.expert) && maps[il][f.expert]==f.slot && f.slot<slots);
        }
        for (int e : selected) {
            int slot = maps[il][e];
            assert(occupied.insert(slot).second);
            assert((slot>=slots)==bool(on_cpu.count(e)));
        }
        int count = 0;
        for (int s=0; s<slots; ++s) {
            int key = cache.key_of[s];
            if (key>=0) {
                assert(key<layers*experts && maps[key/experts][key%experts]==s);
                ++count;
            }
        }
        assert(count==cache.n_filled);
        for (int l=0; l<layers; ++l) {
            for (int e=0; e<experts; ++e) {
                int s = maps[l][e];
                assert(s>=0 && (s>=slots || cache.key_of[s]==l*experts+e));
            }
        }
        std::cout << hits << ' ' << fills.size() << ' ' << cpu.size() << '\n';
    }
    std::cerr << cost.evaluated << ' ' << cost.changed << '\n';
}
