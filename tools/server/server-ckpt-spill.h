#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <vector>

struct server_ckpt_spill_file {
    std::string path;
    std::array<uint64_t, 3> sizes = {};
    ~server_ckpt_spill_file();
};

struct server_ckpt_spill_buffer {
    const uint8_t * data;
    size_t size;
};

class server_ckpt_spill_store {
public:
    explicit server_ckpt_spill_store(const std::string & dir);
    bool ready() const { return ready_; }
    std::shared_ptr<server_ckpt_spill_file> write(int slot, const std::array<server_ckpt_spill_buffer, 3> & buffers, uint64_t & written);
    static bool read(const server_ckpt_spill_file & file, std::array<std::vector<uint8_t>, 3> & buffers);
    static void cleanup(const std::string & dir);
    static void cleanup_process_dirs(const std::string & dir);
    static int process_id();

private:
    std::string dir_;
    bool ready_ = false;
};

template<typename List, typename Fn>
void server_ckpt_spill_older(List & list, size_t keep, Fn fn) {
    size_t count = list.size() > keep ? list.size() - keep : 0;
    for (auto it = list.begin(); count > 0; ++it, --count) {
        fn(*it);
    }
}
