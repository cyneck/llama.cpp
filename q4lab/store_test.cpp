#include "../src/q4-store.h"
#include <cassert>
#include <cstdio>

int main(int argc,char ** argv) {
    assert(argc==3);
    llama_file file(argv[1],"rb");
    llama_mmap gguf(&file,0);
    q4_store store;
    assert(store.load(argv[2],gguf.size()));
    const auto * base = (const uint8_t *)gguf.addr();
    for (const auto & item : store.offsets) {
        assert(store.bind(base+item.first,item.first,item.second.size));
    }
    assert(!store.offsets.empty());
    const auto first = store.offsets.begin();
    const auto n = first->second.size;
    std::vector<uint8_t> out(2*n,0);
    assert(!store.bind(out.data(),first->first,n));
    assert(!store.copy(out.data(),base,n,1));
    assert(!store.copy(out.data(),base+first->first,n-1,1));
    for (const auto & item : store.offsets) {
        const auto * src = base+item.first;
        size_t count = store.offsets.count(item.first+n) ? 2 : 1;
        assert(store.copy(out.data(),src,n,count));
        assert(memcmp(out.data(),src,count*n)==0);
    }
    printf("verified %zu tensor slices, cold copies matched, negative checks passed\n",store.verified.size());
}
