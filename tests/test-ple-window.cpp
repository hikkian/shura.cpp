#include "../src/llama-ple-window.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include "../src/llama-impl.h"

void llama_log_internal(ggml_log_level, const char *, ...) {}
std::string format(const char *, ...) { return "format error"; }

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

static void check(bool value, const char * message) {
    if (!value) { std::fprintf(stderr, "%s\n", message); std::exit(1); }
}

static bool resident(char * p, size_t page) {
    unsigned char status = 0;
    check(mincore(p, page, &status) == 0, "mincore failed");
    return status & 1;
}

static void touch(char * p) {
    volatile char value = *p;
    (void) value;
}

int main() {
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    char path[] = "./ple-window-XXXXXX";
    const int fd = mkstemp(path);
    check(fd >= 0, "mkstemp failed");
    unlink(path);
    const size_t size = 64 * 1024 * 1024;
    check(ftruncate(fd, size) == 0, "ftruncate failed");
    char * map = (char *) mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    check(map != MAP_FAILED, "mmap failed");
    const size_t stride = 1024 * 1024;
    for (size_t i = 0; i < 32; ++i) { map[i * stride] = (char) i; }
    map[26 * stride + page] = 1;
    check(msync(map, size, MS_SYNC) == 0, "msync failed");
    check(madvise(map, size, MADV_DONTNEED) == 0, "initial madvise failed");
    check(posix_fadvise(fd, 0, size, POSIX_FADV_DONTNEED) == 0, "initial fadvise failed");
    check(madvise(map, size, MADV_RANDOM) == 0, "madvise random failed");
    const pid_t child = fork();
    check(child >= 0, "fork failed");
    if (child == 0) {
        setenv("SHURA_PLE_WINDOW", "1", 1);
        FILE * child_fp = fdopen(dup(fd), "rb");
        check(child_fp != nullptr, "fdopen failed");
        std::unique_ptr<llama_mmap> mapping;
        {
            llama_file file(child_fp);
            mapping.reset(new llama_mmap(&file, 0, false, { { 0, size } }));
        }
        fclose(child_fp);
        for (size_t i = 0; i < 10; ++i) {
            llama_prefetch({ { (char *) mapping->addr() + i * stride, page } }, 32);
        }
        const auto on = llama_ple_window_get_stats();
        check(on.portions == 10 && on.release_calls == 2 && on.errors == 0, "enabled mapping did not release pages");
        mapping.reset();
        check(llama_ple_window_get_stats().portions == 10, "destroyed mapping lost totals");
        _exit(0);
    }
    int status = 0;
    check(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0, "enabled mapping test failed");
    unsetenv("SHURA_PLE_WINDOW");
    FILE * fp = fdopen(dup(fd), "rb");
    check(fp != nullptr, "fdopen failed");
    {
        llama_file file(fp);
        llama_mmap mapping(&file, 0, false, { { 0, size } });
        for (size_t i = 0; i < 10; ++i) {
            llama_prefetch({ { (char *) mapping.addr() + i * stride, page } }, 32);
        }
        const auto off = llama_ple_window_get_stats();
        check(off.portions == 0 && off.release_calls == 0 && off.errors == 0, "disabled window recorded work");
    }
    fclose(fp);
    llama_ple_window window(map, size, fd, 8, size);
    auto send = [&](llama_ple_window & w, size_t index, size_t tokens) {
        touch(map + index * stride);
        w.record({ { map + index * stride, page } }, tokens);
    };
    send(window, 0, 32);
    send(window, 1, 32);
    for (size_t i = 2; i < 8; ++i) { send(window, i, 32); }
    send(window, 0, 32);
    check(resident(map, page), "overlapping page was evicted");
    check(resident(map + stride, page), "recent page was evicted");
    send(window, 9, 31);
    check(window.stats().portions == 9 && window.stats().release_calls == 0, "short call changed window");
    send(window, 10, 32);
    check(!resident(map + stride, page), "old page was not evicted");
    check(resident(map, page), "protected page was evicted");
    check(window.stats().bytes_released == page && window.stats().release_calls == 1 && window.stats().errors == 0, "wrong release totals");
    llama_ple_window capped(map, size, fd, 8, 2 * page);
    send(capped, 20, 32);
    send(capped, 21, 32);
    send(capped, 22, 32);
    check(!resident(map + 20 * stride, page) && resident(map + 21 * stride, page), "cap did not evict oldest page");
    check(capped.stats().bytes_released == page && capped.stats().release_calls == 1, "wrong cap totals");
    llama_ple_window partial(map, size, fd, 2, size);
    touch(map + 26 * stride);
    touch(map + 26 * stride + page);
    partial.record({ { map + 26 * stride, 2 * page } }, 32);
    partial.record({ { map + 26 * stride + page, page } }, 32);
    send(partial, 27, 32);
    check(partial.stats().bytes_released == page && resident(map + 26 * stride + page, page), "partial overlap was not protected");
    llama_ple_window failing(map, size, -1, 1, size);
    send(failing, 24, 32);
    send(failing, 25, 32);
    check(failing.stats().errors == 1 && failing.stats().last_errno != 0 && failing.stats().release_calls == 1, "fadvise error not counted");
    check(munmap(map, size) == 0, "munmap failed");
    close(fd);
    return 0;
}
#else
int main() { return 0; }
#endif
