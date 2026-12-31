#pragma once
#include "llama-mmap.h"
#include <cstring>
#include <fstream>
#include <map>
#include <string>

// Read-only mirror. Verify every extent against actual live tensor data before
// exposing any addresses. The caller keeps both files immutable until teardown.
struct q4_store {
    struct extent { size_t offset, size; };
    std::unique_ptr<llama_file> file;
    std::unique_ptr<llama_mmap> mapping;
    std::map<size_t,extent> offsets;
    std::map<uintptr_t,llama_memory_range> verified;
    uint64_t copied = 0;

    bool load(const char * path, size_t source_size) {
        std::ifstream in(std::string(path)+".map");
        size_t version, bytes, count;
        if (!(in>>version>>bytes>>count) || version!=1 || bytes!=source_size ||
                !count || count>512*256*3 || mapping) {
            return false;
        }
        file = std::make_unique<llama_file>(path,"rb");
        if (!file->size()) {
            return false;
        }
        mapping = std::make_unique<llama_mmap>(file.get(),0);
        for (size_t i=0; i<count; ++i) {
            size_t src,dst,n;
            if (!(in>>src>>dst>>n) || !n || n>bytes || src>bytes-n ||
                    n>mapping->size() || dst>mapping->size()-n ||
                    !offsets.emplace(src,extent{dst,n}).second) {
                return false;
            }
        }
        in >> std::ws;
        return in.eof();
    }

    bool bind(const void * src, size_t offset, size_t n) {
        const auto it = offsets.find(offset);
        if (!src || it==offsets.end() || it->second.size!=n) {
            return false;
        }
        const auto * ptr = (const uint8_t *)mapping->addr()+it->second.offset;
        if (std::memcmp(src,ptr,n)!=0) {
            return false;
        }
        verified.emplace((uintptr_t)src,llama_memory_range{ptr,n});
        return true;
    }

    const void * resolve(const void * src, size_t n) const {
        const auto it = verified.find((uintptr_t)src);
        return it!=verified.end() && it->second.size==n ? it->second.addr : src;
    }

    bool copy(uint8_t * dst, const uint8_t * src, size_t stride, size_t count) {
        if (!dst || !src || !stride || !count || count>256) {
            return false;
        }
        for (size_t i=0; i<count; ++i) {
            const auto * p = src+i*stride;
            if (resolve(p,stride)==p) {
                return false;
            }
        }
        for (size_t i=0; i<count; ++i) {
            memcpy(dst+i*stride,resolve(src+i*stride,stride),stride);
        }
        copied += stride*count;
        return true;
    }
};
