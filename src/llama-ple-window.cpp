#include "llama-ple-window.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>

#if defined(__linux__)
#include <unistd.h>
#include <sys/mman.h>
#include <fcntl.h>
#endif

llama_ple_window::llama_ple_window(void * base, size_t size, int fd, size_t portions, size_t cap) :
    base(base), size(size), fd(fd), limit(portions), cap(cap) {}

size_t llama_ple_window::held_bytes() const {
    llama_memory_ranges all;
    for (const auto & portion : window) {
        all.insert(all.end(), portion.begin(), portion.end());
    }
    std::sort(all.begin(), all.end(), [](const llama_memory_range & a, const llama_memory_range & b) {
        return (uintptr_t) a.addr < (uintptr_t) b.addr;
    });
    uintptr_t end = 0;
    size_t bytes = 0;
    for (const auto & range : all) {
        const uintptr_t start = (uintptr_t) range.addr;
        const uintptr_t last = start + range.size;
        if (last > end) {
            bytes += last - std::max(start, end);
            end = last;
        }
    }
    return bytes;
}

void llama_ple_window::release_oldest() {
#if defined(__linux__)
    auto old = std::move(window.front());
    window.pop_front();
    llama_memory_ranges keep;
    for (const auto & portion : window) {
        keep.insert(keep.end(), portion.begin(), portion.end());
    }
    std::sort(keep.begin(), keep.end(), [](const llama_memory_range & a, const llama_memory_range & b) {
        return (uintptr_t) a.addr < (uintptr_t) b.addr;
    });
    size_t k = 0;
    for (const auto & range : old) {
        uintptr_t pos = (uintptr_t) range.addr;
        const uintptr_t end = pos + range.size;
        while (k < keep.size() && (uintptr_t) keep[k].addr + keep[k].size <= pos) {
            ++k;
        }
        size_t j = k;
        auto release = [&](uintptr_t first, uintptr_t last) {
            if (first >= last) { return; }
            const size_t len = last - first;
            ++totals.release_calls;
            const int madv_err = madvise((void *) first, len, MADV_DONTNEED);
            if (madv_err != 0) {
                ++totals.errors;
                totals.last_errno = errno;
            }
            const int err = posix_fadvise(fd, (off_t) (first - (uintptr_t) base), (off_t) len, POSIX_FADV_DONTNEED);
            if (err) {
                ++totals.errors;
                totals.last_errno = err;
            }
            if (!madv_err && !err) { totals.bytes_released += len; }
        };
        while (j < keep.size() && (uintptr_t) keep[j].addr < end) {
            const uintptr_t first = (uintptr_t) keep[j].addr;
            release(pos, std::min(first, end));
            pos = std::max(pos, first + keep[j].size);
            if (pos >= end) { break; }
            ++j;
        }
        release(pos, end);
    }
#else
    window.pop_front();
#endif
}

void llama_ple_window::record(const llama_memory_ranges & ranges, size_t n_tokens) {
#if defined(__linux__)
    if (n_tokens < 32) { return; }
    llama_memory_ranges portion;
    const uintptr_t begin = (uintptr_t) base;
    const uintptr_t end = begin + size;
    for (const auto & range : ranges) {
        const uintptr_t first = std::max(begin, (uintptr_t) range.addr);
        const uintptr_t last = std::min(end, (uintptr_t) range.addr + range.size);
        if (first < last) { portion.push_back({ (const void *) first, last - first }); }
    }
    if (portion.empty()) { return; }
    window.push_back(std::move(portion));
    ++totals.portions;
    while (window.size() > limit || (!window.empty() && held_bytes() > cap)) {
        release_oldest();
    }
#else
    (void) ranges;
    (void) n_tokens;
#endif
}
