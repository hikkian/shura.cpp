#include "server-ckpt-spill.h"

#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <system_error>

#ifdef _WIN32
#include <process.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {
std::atomic<uint64_t> next_file{0};
constexpr uint64_t magic = 0x314c4c4950534b43ull;
struct header {
    uint64_t magic;
    uint64_t sizes[3];
    uint64_t checksum;
};

// FNV-1a over 64-bit words (then the tail bytes): one multiply per 8 bytes, ~8x faster than per byte on 66 MiB checkpoints
uint64_t checksum(uint64_t h, const uint8_t * data, size_t size) {
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        uint64_t w;
        std::memcpy(&w, data + i, 8);
        h = (h ^ w) * 1099511628211ull;
    }
    for (; i < size; ++i) {
        h = (h ^ data[i]) * 1099511628211ull;
    }
    return h;
}

}

int server_ckpt_spill_store::process_id() {
#ifdef _WIN32
    return _getpid();
#else
    return (int) getpid();
#endif
}

server_ckpt_spill_file::~server_ckpt_spill_file() {
    if (!path.empty()) {
        std::remove(path.c_str());
    }
}

server_ckpt_spill_store::server_ckpt_spill_store(const std::string & dir) : dir_(dir) {
    std::error_code ec;
    const bool created = std::filesystem::create_directories(dir_, ec);
    if (ec) { return; }
#ifndef _WIN32
    if (created && chmod(dir_.c_str(), 0700) != 0) { return; }
#else
    (void) created;
#endif
    ready_ = std::filesystem::is_directory(dir_, ec) && !ec;
    if (ready_) { cleanup(dir_); }
}

void server_ckpt_spill_store::cleanup(const std::string & dir) {
#ifndef _WIN32
    std::error_code ec;
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        const std::string prefix = "shura-ckpt-";
        if (name.compare(0, prefix.size(), prefix) != 0) { continue; }
        int pid = 0, slot = 0;
        unsigned long long counter = 0;
        const char * first = name.data() + prefix.size();
        const char * last = name.data() + name.size();
        auto p = std::from_chars(first, last, pid);
        if (p.ec != std::errc() || p.ptr == last || *p.ptr != '-') { continue; }
        auto q = std::from_chars(p.ptr + 1, last, slot);
        if (q.ec != std::errc() || q.ptr == last || *q.ptr != '-') { continue; }
        auto r = std::from_chars(q.ptr + 1, last, counter);
        if (r.ec != std::errc() || std::string(r.ptr, last) != ".bin" || pid <= 0 || slot < 0 ||
                name != prefix + std::to_string(pid) + "-" + std::to_string(slot) + "-" + std::to_string(counter) + ".bin") { continue; }
        auto status = it->symlink_status(ec);
        if (ec) { ec.clear(); continue; }
        if (!std::filesystem::is_regular_file(status)) { continue; }
        if (kill(pid, 0) == -1 && errno == ESRCH) {
            std::filesystem::remove(it->path(), ec);
            ec.clear();
        }
    }
#else
    (void) dir;
#endif
}

void server_ckpt_spill_store::cleanup_process_dirs(const std::string & dir) {
#ifndef _WIN32
    std::error_code ec;
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        const std::string prefix = "shura-ckpt-";
        if (name.compare(0, prefix.size(), prefix) != 0) { continue; }
        int pid = 0;
        const char * first = name.data() + prefix.size();
        const char * last = name.data() + name.size();
        auto parsed = std::from_chars(first, last, pid);
        if (parsed.ec != std::errc() || parsed.ptr != last || pid <= 0 || name != prefix + std::to_string(pid)) { continue; }
        if (kill(pid, 0) != -1 || errno != ESRCH) { continue; }
        auto status = it->symlink_status(ec);
        if (ec) { ec.clear(); continue; }
        if (!std::filesystem::is_directory(status)) { continue; }
        cleanup(it->path().string());
        std::filesystem::remove(it->path(), ec);
        ec.clear();
    }
#else
    (void) dir;
#endif
}

std::shared_ptr<server_ckpt_spill_file> server_ckpt_spill_store::write(int slot, const std::array<server_ckpt_spill_buffer, 3> & buffers, uint64_t & written) {
    written = 0;
    if (!ready_) { return {}; }
    auto file = std::make_shared<server_ckpt_spill_file>();
    header h = {magic, {}, 14695981039346656037ull};
    for (size_t i = 0; i < buffers.size(); ++i) {
        h.sizes[i] = buffers[i].size;
        file->sizes[i] = buffers[i].size;
        h.checksum = checksum(h.checksum, buffers[i].data, buffers[i].size);
    }
    FILE * out = nullptr;
    do {
        std::string candidate = dir_ + "/shura-ckpt-" + std::to_string(process_id()) + "-" + std::to_string(slot) + "-" + std::to_string(next_file.fetch_add(1, std::memory_order_relaxed)) + ".bin";
#ifdef _WIN32
        out = std::fopen(candidate.c_str(), "wbx");
#else
        int fd = open(candidate.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (fd >= 0) {
            out = fdopen(fd, "wb");
            if (!out) { int error = errno; close(fd); std::remove(candidate.c_str()); errno = error; }
        }
#endif
        if (out) { file->path = std::move(candidate); }
    } while (!out && errno == EEXIST);
    if (!out) { return {}; }
    bool ok = true;
    auto write_buf = [&](const void * data, size_t size) {
        if (!ok || !size) { return; }
        const size_t n = std::fwrite(data, 1, size, out);
        written += n;
        ok = n == size;
    };
    write_buf(&h, sizeof(h));
    for (const auto & b : buffers) { write_buf(b.data, b.size); }
    if (std::fflush(out) != 0) { ok = false; }
    if (std::fclose(out) != 0) { ok = false; }
    std::error_code ec;
    uint64_t size = std::filesystem::file_size(file->path, ec);
    uint64_t expected = sizeof(h);
    for (const auto & b : buffers) { expected += b.size; }
    if (!ok || ec || size != expected) { return {}; }
    return file;
}

bool server_ckpt_spill_store::read(const server_ckpt_spill_file & file, std::array<std::vector<uint8_t>, 3> & buffers) {
    std::ifstream in(file.path, std::ios::binary | std::ios::ate);
    if (!in) { return false; }
    auto end = in.tellg();
    if (end < (std::streamoff) sizeof(header) || !in.seekg(0)) { return false; }
    header h;
    if (!in.read(reinterpret_cast<char *>(&h), sizeof(h)) || h.magic != magic) { return false; }
    uint64_t remaining = (uint64_t) end - sizeof(h);
    for (size_t i = 0; i < buffers.size(); ++i) {
        if (h.sizes[i] != file.sizes[i] || h.sizes[i] > remaining || h.sizes[i] > std::numeric_limits<size_t>::max()) { return false; }
        remaining -= h.sizes[i];
    }
    if (remaining != 0) { return false; }
    uint64_t hash = 14695981039346656037ull;
    try {
        for (size_t i = 0; i < buffers.size(); ++i) {
            buffers[i].resize((size_t) h.sizes[i]);
            if (!buffers[i].empty() && !in.read(reinterpret_cast<char *>(buffers[i].data()), buffers[i].size())) { return false; }
            hash = checksum(hash, buffers[i].data(), buffers[i].size());
        }
    } catch (const std::bad_alloc &) { return false; }
    return hash == h.checksum;
}
