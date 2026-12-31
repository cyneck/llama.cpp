// Standalone Linux test. Link with section GC to exercise the production CRF planner.
#include "../src/llama-moe-cache.cpp"
#include <cassert>
#include <random>
void ggml_abort(const char *, int, const char *, ...) { std::abort(); }
void llama_prefetch(llama_memory_ranges) {} // no physical I/O

static int replay(const std::vector<int> & stream, bool on) {
    moe_cache_lru cache;
    cache.init(1,64,8);
    int32_t map[64];
    std::fill_n(map,64,8);
    cache.slot_map[0] = map;
    q4_window p;
    p.enable(1,4096);
    int misses = 0;
    for (int e : stream) {
        p.begin(0,{e});
        std::vector<moe_cache_lru::fill> in{{e,0}}, out, cpu;
        size_t hits = 0;
        if (on && p.skip(0,in,map,8,cache.n_filled==8)) {
            assert(map[e]==8);
            ++misses;
        } else {
            assert(cache.plan(0,&e,1,1,1,0,[](size_t){return size_t(0);},out,cpu,hits));
            misses += out.size();
            assert(hits+out.size()==1 && map[e]<8 && cache.key_of[map[e]]==e);
        }
        for (int j=0;j<64;++j) {
            assert(map[j]==8 || (map[j]>=0 && map[j]<8 && cache.key_of[map[j]]==j));
        }
        for (int j=0;j<8;++j) {
            assert(cache.key_of[j]<0 || map[cache.key_of[j]]==j);
        }
    }
    return misses;
}

int main() {
    q4_sata s;
    s.tree[0]={{0,{2,990}},{1,{3,800}},{2,{3,800}}};
    assert(s.predict(0,{0,1,2})==2);
    auto & p = s.policy;
    p.enable(2,8192);
    assert(s.predict(0,{0,1,2})==3);
    p.begin(0,{0});
    p.charge(4096);
    assert(!p.allow(259,4097) && p.allow(259,4096));
    p.accept(259,4096);
    p.begin(1,{3});
    assert(p.checked==1 && p.correct==1 && !p.allow(258,1));
    for (int i=1;i<=3;++i) {
        p.begin(0,{0});
        assert(p.allow(259,1)==(i==3));
    }
    int32_t map[]={0,2,2};
    std::vector<moe_cache_lru::fill> mixed{{0,0},{1,1}};
    assert(!p.skip(0,mixed,map,2,true));
    assert(!p.skip(0,mixed,map,2,false));
    std::mt19937 rng(42);
    std::vector<int> scan, shift, noise;
    for (int i=0;i<4096;++i) {
        scan.push_back(i%16<8 ? i%8 : 8+(i/16*8+i%8)%56);
        shift.push_back((i/64%8)*8+i%8);
        noise.push_back(rng()%64);
    }
    for (const auto & ids : {scan,shift,noise}) {
        printf("host misses / 4096: CRF=%d window=%d\n",replay(ids,false),replay(ids,true));
    }
}
