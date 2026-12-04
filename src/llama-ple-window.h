#pragma once

#include "llama-mmap.h"
#include "llama.h"

#include <cstdint>
#include <deque>
#include <vector>

struct llama_ple_window_stats {
    uint64_t portions = 0;
    uint64_t bytes_released = 0;
    uint64_t release_calls = 0;
    uint64_t errors = 0;
    int last_errno = 0;
};

class llama_ple_window {
public:
    llama_ple_window(void * base, size_t size, int fd, size_t portions, size_t cap);
    void record(const llama_memory_ranges & ranges, size_t n_tokens);
    llama_ple_window_stats stats() const { return totals; }

private:
    void release_oldest();
    size_t held_bytes() const;
    void * base;
    size_t size;
    int fd;
    size_t limit;
    size_t cap;
    std::deque<llama_memory_ranges> window;
    llama_ple_window_stats totals;
};

LLAMA_API llama_ple_window_stats llama_ple_window_get_stats();
