#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

// Host lookup thread only. No pointers to weights, slots or pending work.
struct q4_window {
    uint64_t cap = 0, epoch = 1, demand = 0, hints = 0;
    uint64_t total = 0, bypass = 0, suppressed = 0, checked = 0, correct = 0;
    int last = -1, expected = -1;
    std::vector<uint64_t> seen, sent, ghost, resume;
    uint64_t retreats = 0;

    void enable(int layers, uint64_t budget) {
        seen.resize(layers*256);
        sent.resize(layers*256);
        ghost.resize(layers*256);
        resume.resize(layers);
        cap = budget;
    }

    void begin(int layer, const std::vector<int32_t> & ids) {
        if (layer <= last) {
            ++epoch;
            demand = hints = 0;
        }
        if (expected >= 0 && expected/256 == layer) {
            ++checked;
            correct += std::find(ids.begin(), ids.end(), expected%256) != ids.end();
        }
        expected = -1;
        last = layer;
    }

    template<class Fills>
    bool skip(int layer, const Fills & fills, const int32_t * slots, int count, bool full) {
        bool cold = full && slots && !fills.empty();
        for (const auto & f : fills) {
            auto & t = seen[layer*256+f.expert];
            if ((t && epoch-t <= 8) || (slots && slots[f.expert] < count)) {
                cold = false;
            }
            auto & skipped = ghost[layer*256+f.expert];
            if (skipped && epoch-skipped <= 8 && epoch >= resume[layer]) {
                resume[layer] = epoch+512;
                ++retreats;
            }
            skipped = 0;
            t = epoch;
        }
        cold = cold && epoch >= resume[layer];
        if (cold) {
            for (const auto & f : fills) {
                ghost[layer*256+f.expert] = epoch;
            }
        }
        bypass += cold ? fills.size() : 0;
        return cold;
    }

    void charge(uint64_t bytes) {
        demand += bytes;
        total += bytes;
    }

    bool allow(int key, uint64_t bytes) {
        if ((sent[key] && epoch-sent[key] < 3) || demand+hints+bytes > cap) {
            ++suppressed;
            return false;
        }
        return true;
    }

    void accept(int key, uint64_t bytes) {
        sent[key] = epoch;
        expected = key;
        hints += bytes;
    }
};
