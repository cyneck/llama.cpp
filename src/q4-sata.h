#pragma once

#include "llama-mmap.h"
#include "q4-window.h"
#include <array>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <fstream>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

// Offline depth-two trie: (source layer, expert) -> next-layer expert.
// Only hints are issued. The original backing store is always authoritative.
struct q4_sata {
    struct edge { int target; int confidence; };
    std::map<int, std::map<int, edge>> tree;
    std::map<int, std::vector<llama_memory_range>> index; // layer*256+expert
    q4_window policy;
    int previous = -1;
    uint64_t window = 0;
    uint64_t suggested = 0, resident = 0, submitted = 0, dropped = 0, bytes = 0;
    std::atomic<uint64_t> issued{0};
    std::mutex mutex;
    std::condition_variable ready;
    llama_memory_ranges pending;
    std::thread worker;
    bool stop = false, busy = false;
    static constexpr size_t limit = 1024*1024;

    bool load(const char * path, int layers, int experts) {
        if (!path || !*path || layers<2 || layers>512 || experts<1 || experts>256 || !tree.empty()) {
            return false;
        }
        std::ifstream in(path);
        int version, nl, ne, count;
        if (!(in >> version >> nl >> ne >> count) || version!=1 || nl!=layers || ne!=experts ||
                count<1 || count>nl*ne) {
            return false;
        }
        decltype(tree) tmp;
        for (int i=0; i<count; ++i) {
            int l,e,t,c;
            if (!(in >> l >> e >> t >> c) || l<0 || l>=nl-1 || e<0 || e>=ne ||
                    t<0 || t>=ne || c<750 || c>1000 || !tmp[l].emplace(e,edge{t,c}).second) {
                return false;
            }
        }
        in >> std::ws;
        if (!in.eof()) {
            return false;
        }
        tree.swap(tmp);
        return true;
    }

    int predict(int layer, const std::vector<int32_t> & ids) const {
        auto node = tree.find(layer);
        if (node==tree.end()) {
            return -1;
        }
        int best = -1, score = -1;
        if (policy.cap && ids.size() > 1) {
            std::array<int,256> votes{};
            for (int e : ids) {
                auto it = node->second.find(e);
                if (it != node->second.end()) {
                    const int target = it->second.target;
                    const int sum = (votes[target] += it->second.confidence);
                    if (sum > score) {
                        score = sum;
                        best = target;
                    }
                }
            }
            return best;
        }
        for (int e : ids) {
            auto it = node->second.find(e);
            if (it!=node->second.end() && it->second.confidence>score) {
                score = it->second.confidence;
                best = it->second.target;
            }
        }
        return best;
    }

    void start() {
        worker = std::thread([this] {
            std::unique_lock<std::mutex> lock(mutex);
            for (;;) {
                ready.wait(lock,[this]{ return stop || busy; });
                if (stop && !busy) {
                    return;
                }
                llama_memory_ranges work;
                work.swap(pending);
                lock.unlock();
                try {
                    llama_prefetch(std::move(work));
                    ++issued;
                } catch (...) {
                    // Advisory only. Normal demand reads are unaffected.
                }
                lock.lock();
                busy = false;
            }
        });
    }

    void submit(int layer, int e) {
        auto it = index.find(layer*256+e);
        if (it==index.end()) {
            return;
        }
        size_t n = 0;
        for (auto r : it->second) {
            if (r.size>(policy.cap ? 4*limit : limit)-n) {
                ++dropped;
                return;
            }
            n += r.size;
        }
        if (policy.cap && !policy.allow(layer*256+e, n)) {
            ++dropped;
            return;
        }
        std::unique_lock<std::mutex> lock(mutex,std::try_to_lock);
        if (bytes-window+n>4*limit || !lock || busy || stop || !worker.joinable() || !n) {
            ++dropped;
            return;
        }
        pending = it->second;
        busy = true;
        if (policy.cap) {
            policy.accept(layer*256+e, n);
        }
        bytes += n;
        ++submitted;
        ready.notify_one();
    }

    void finish() {
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stop = true;
            }
            ready.notify_one();
            worker.join();
        }
    }

    ~q4_sata() { finish(); }
};
