#include "../tools/server/server-ckpt-spill.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <list>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

static void check(bool value, const char * message) {
    if (!value) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

int main() {
#ifdef _WIN32
    return 0;
#else
    char dir[] = "/tmp/shura-ckpt-test-XXXXXX";
    check(mkdtemp(dir) != nullptr, "mkdtemp failed");
    const std::string stale = std::string(dir) + "/shura-ckpt-2147483647-2-4.bin";
    const std::string other = std::string(dir) + "/unrelated.bin";
    std::ofstream(stale).put('x');
    std::ofstream(other).put('x');
    const std::string stale_dir = std::string(dir) + "/shura-ckpt-2147483647";
    std::filesystem::create_directory(stale_dir);
    std::ofstream(stale_dir + "/shura-ckpt-2147483647-0-0.bin").put('x');
    server_ckpt_spill_store::cleanup_process_dirs(dir);
    check(!std::filesystem::exists(stale_dir), "stale process directory not removed");
    server_ckpt_spill_store store(dir);
    check(store.ready(), "store unavailable");
    check(!std::filesystem::exists(stale) && std::filesystem::exists(other), "stale cleanup failed");
    std::array<std::vector<uint8_t>, 3> input = {{{1, 2, 3, 4}, {5, 6}, {7, 8, 9}}};
    std::array<server_ckpt_spill_buffer, 3> buffers;
    for (size_t i = 0; i < buffers.size(); ++i) { buffers[i] = {input[i].data(), input[i].size()}; }
    uint64_t written = 0;
    auto file = store.write(1, buffers, written);
    check(file && written > 9, "write failed");
    const std::string path = file->path;
    auto second = store.write(2, buffers, written);
    check(second && second->path != path, "slot filenames collided");
    second.reset();
    std::array<std::vector<uint8_t>, 3> output;
    check(server_ckpt_spill_store::read(*file, output) && output == input, "round trip failed");
    {
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(-1, std::ios::end);
        f.put('\0');
    }
    check(!server_ckpt_spill_store::read(*file, output), "corruption not detected");
    file.reset();
    check(!std::filesystem::exists(path), "file not deleted");
    auto missing = store.write(1, buffers, written);
    check((bool) missing, "second write failed");
    std::filesystem::remove(missing->path);
    check(!server_ckpt_spill_store::read(*missing, output), "missing file not detected");
    missing.reset();
    std::list<int> list = {1, 2, 3, 4, 5};
    std::vector<int> older;
    server_ckpt_spill_older(list, 2, [&](int x) { older.push_back(x); });
    check(older == std::vector<int>({1, 2, 3}), "keep ordering failed");
    older.clear();
    server_ckpt_spill_older(list, 0, [&](int x) { older.push_back(x); });
    check(older.size() == 5, "keep zero failed");
    older.clear();
    server_ckpt_spill_older(list, 9, [&](int x) { older.push_back(x); });
    check(older.empty(), "keep greater than count failed");
    std::filesystem::remove_all(dir);
    return 0;
#endif
}
