<h1 align="center">
  <img src="docs/assets/shura-banner.svg" alt="shura.cpp — Shura Tartib inference engine for large MoE models on 16 GB consumer GPUs" width="880">
</h1>

<p align="center">
  <b>The inference engine of <a href="https://github.com/hikkian/shura">Shura</a>.</b><br>
  Run 20+ GB Mixture-of-Experts models on one consumer GPU alongside your desktop — without locking system RAM.
</p>

<p align="center">
  <a href="https://github.com/hikkian/shura.cpp/releases/tag/shura-engine-1.1.1"><img src="https://img.shields.io/badge/Release-v1.1.1%20(Shura%20Tartib)-0e9384.svg" alt="Release v1.1.1"></a>
  <a href="https://github.com/hikkian/shura.cpp/blob/s2-hotcold/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="#shura-tartib---tartib"><img src="https://img.shields.io/badge/Flag---tartib-10b981.svg" alt="--tartib flag"></a>
</p>

<p align="center">
  <a href="#shura-tartib---tartib">Shura Tartib</a> ·
  <a href="#what-it-adds-to-llamacpp">Features</a> ·
  <a href="#measurements">Measurements</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#limits">Limits</a> ·
  <a href="docs/SHURA.md">Architecture notes</a>
</p>

---

**shura.cpp 1.1.1** builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) v1.0.0 with two core innovations for consumer PCs (16 GB VRAM / 32 GB RAM): **Shura Tartib (`--tartib`)** static zero-duplicate hot/cold expert placement and a **live VRAM governor** that returns GPU memory to browsers, IDEs, and games in a fraction of a second.

<p align="center">
  <img src="docs/assets/tartib-architecture.svg" alt="Shura Tartib (--tartib) vs upstream llama.cpp dynamic expert cache (--moe-cache-mib): static frequency-sorted [hot | cold] layout eliminates runtime GPU-to-CPU syncs, LRU churn, and host RAM duplicates while keeping 1.13-1.53 GiB non-reclaimable RAM" width="880">
</p>

## Shura Tartib (`--tartib`)

Upstream `llama.cpp` gives you two ways to run MoE models larger than VRAM, and both leave performance or desktop RAM on the table:

- **Upstream dynamic expert cache (`--moe-cache-mib`, `ClassLRU`):** Keeps unsorted `0..255` experts in host memory (`~17.5 GiB`) and swaps missed experts into VRAM over PCIe at runtime (`GPU→CPU` `ids` sync + H2D uploads on misses, scattered host reads).
- **Vertical layer split (`-ncmoe`):** Locks upper layers (`18..39`) 100% on CPU (`6.66–9.27 GiB` locked RAM) so every token runs the entire upper half of the network on CPU.

**Shura Tartib** (*order / arrangement* in Arabic) solves both by sorting each layer's 256 routed experts `[hot | cold]` offline (`S2-PACK`) and activating `shura.cpp`'s static zero-duplicate path with one CLI flag (`--tartib`):

- **Zero LRU, zero runtime PCIe fills, zero GPU→CPU sync:** `slot_map` and `cpu_map` are fixed at startup. The top-50% hot experts (`128/256` across all 40 layers) handle `89.9%–92.6%` of routed calls directly in VRAM, while unsorted `S2` -> sorted `S2-PACK` lifts prefill by `+14%–21%` (`874.6 → 993.4–999.7 tok/s` @ `28k`, `668.7 → 808.5 tok/s` @ `100k`).
- **Zero-duplicate RAM (`D-1` + `FADV_DONTNEED`):** After hot slices load into VRAM, `shura.cpp` drops their host copies via `MADV_DONTNEED` + `POSIX_FADV_DONTNEED`.
- **Reclaimable cold tail (`0` SSD writes):** Cold experts stay read-only `mmap`-backed on NVMe (`<1` missed expert per layer on average runs on CPU). Non-reclaimable RAM (`Anon + Shmem`, `VmLck=0.00`) stays **`1.13–1.53 GiB`** even on a **20.52 GB** `UD-IQ4_XS` GGUF.
- **No external map files needed:** `--tartib` enables `SHURA_S2_HOT_MAP=identity` (`0..255` packed order), `SHURA_EXPERTS_FILE=1`, `SHURA_QSA_ROWS=1`, `SHURA_QSA_COMPACT=1`, `SHURA_MTP_WINDOW=32768`, `SHURA_FA_FORCE_TILE=3`, `GGML_CPU_TILED_MM=0`, Direct I/O, and CPU expert overrides in a single switch.

## What it adds to llama.cpp

**Sharing the card with your desktop**

<p align="center">
  <img src="docs/assets/vram-sharing.svg" alt="Two states of 16 GB VRAM: when desktop is idle the hot expert cache grows; when desktop apps need VRAM, 1 GiB returns in 0.14 to 0.31 seconds while inference keeps running" width="880">
</p>

- **Live resize of the expert cache & VRAM governor:** Watches free GPU memory, grows the hot expert cache into idle VRAM, and shrinks it within **0.14–0.31 s** when a game or browser needs VRAM (`/vram`, `/vram/policy`, `/vram/pause`, `/vram/journal`).
- **Graph-level abort + pause/resume:** Interrupts non-recurrent graphs cleanly between nodes/ubatches when desktop memory pressure spikes; parks/restores slots in `52–60 ms`.

**Long-context speed & RDNA3 kernels**

- **Sparse QSA row lists (`SHURA_QSA_ROWS=1`, `SHURA_QSA_COMPACT=1`):** Decode flash-attention attends only over selected K/V rows (`+60.1%` decode speed at `200k/180k`: `22.62 -> 36.22 tok/s`) and skips empty MTP `blk.40` indexer planes.
- **MTP draft window (`SHURA_MTP_WINDOW=32768`):** Limits draft attention to the recent window while target verification covers full context (`96.9%` acceptance at `28k`).
- **HIP decode & prefill kernels:** GQA-vectorised decode (`q8_0`, `q4_0`, `q5_0`), `SHURA_FA_FORCE_TILE=3`, `SHURA_FA_EDGE=1`, `SHURA_KV_VMM=1` virtual-memory KV growth, and persistent pinned host rings (`SHURA_S2_PINNED_RING=1`).

## Measurements

All numbers below were measured directly on **Ryzen 5 5600, Radeon RX 7800 XT 16 GB VRAM (`gfx1101`), 32 GB DDR4, Fedora Linux (`zram`)** running `Qwen4-35B-A3B` (`UD-IQ4_XS` `S2-PACK` 20.52 GB + `engram-Q8_0` `--ple` + `q5_0` KV + `MTP f16`):

<p align="center">
  <img src="docs/assets/tartib-benchmarks.svg" alt="Shura Tartib benchmarks: 1.13-1.22 GiB non-reclaimable RAM vs 6.66-9.27 GiB layer split, and 59.46 to 67.60 tok/s decode speed on 16 GB RX 7800 XT" width="880">
</p>

| Benchmark / Scenario | Baseline | shura.cpp v1.1.1 (`--tartib`) | Conditions |
|---|---|---|---|
| **Decode @ `128k / 28k`** (`mmproj` + governor) | `38.7 tok/s` (`IQ3` layer-split) | **`59.46 tok/s`** (`96.9%` acc) | `-ub 2048`, Dec 7 MTP `n=3`, `0` pauses `>250 ms`, `1.96 GiB` free VRAM |
| **Decode @ `16k` code** (text-only) | — | **`67.60 tok/s`** (`80.0%` acc) | `MTP n=3`, `~1.13 GiB` non-reclaimable RAM |
| **Decode @ `200k / 180k`** (`mmproj` + governor) | `22.62 tok/s` (dense mask `S2`) | **`36.22 tok/s`** (**`+60.1%`**) | `SHURA_QSA_ROWS=1`, `MTP_WINDOW=32768`, `-ub 512` |
| **Prefill @ `128k / 28k`** / **`100k`** | `874.6` / `668.7` (unsorted `S2`) | **`993.4–999.7`** / **`808.5 tok/s`** | `-ub 2048`, sorted `[hot \| cold]` `S2-PACK` |
| **Non-reclaimable RAM (`128k` / `200k`)** | `6.66` / `7.86 GiB` (`9.27` `IQ3`) | **`1.13` / `1.22 GiB`** (`VmLck=0.00`) | `5.9×–7.6×` less locked desktop RAM (`0` SSD writes) |
| **`7G` cgroup stress test (`MemorySwapMax=0`)** | — | **`57.40`** (`ru`) / **`53.62 tok/s`** (`code`) | `fincore_before = 0.0 GiB`, `9.83 GiB` page steals forced, `0` pauses `>250 ms` |
| **`--tartib` KL vs `Q8_0`** (`en` / `ru` / `code`) | `0.06398 / 0.07285 / 0.04249` | **`0.06399 / 0.07264 / 0.04239`** | Identical within `<= 0.2 SE` (`-c 1024`, top-64, exact attn) |

*Note on `121`-task general evaluation:* `--tartib` single-flag KL (`en/ru/code`) and a 24/24 multi-turn chat stability check (`2.75–4.37 s/turn`, 0 hangs) passed in full; on `manifest-general-v2.json` (`--ctx-checkpoints 0 --judge off`), the first `17` completed tasks achieved `14/16` (`87.5%`) non-judge precheck pass rate (`50–57 tok/s` live, `0` engine hangs) before an external session `SIGTERM` paused the run (remaining tasks can resume cleanly via `--resume`).

## Quick start

### Option 1: Prebuilt Linux binaries

Download prebuilt archives for **AMD ROCm (`hip`)**, **NVIDIA (`cuda`)**, **Vulkan**, **Intel (`sycl`)**, or **CPU** from [**Releases (`shura-engine-1.1.1`)**](https://github.com/hikkian/shura.cpp/releases/tag/shura-engine-1.1.1).

### Option 2: Build from source

```bash
git clone https://github.com/hikkian/shura.cpp.git
cd shura.cpp
```

AMD (ROCm / HIP, set `GPU_TARGETS` to your GPU, e.g. `gfx1101` for RX 7800 XT):

```bash
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1101 -DLLAMA_BUILD_MTMD=ON \
  -DGGML_CUDA_FA_QUANTS="q8_0-q8_0;f16-f16;q5_0-q5_0;q8_0-q5_0;q4_0-q4_0"
cmake --build build-hip --target llama-server llama-perplexity
```

NVIDIA (CUDA):

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<arch> -DLLAMA_BUILD_MTMD=ON \
  -DGGML_CUDA_FA_QUANTS="q8_0-q8_0;f16-f16;q5_0-q5_0;q8_0-q5_0;q4_0-q4_0"
cmake --build build-cuda --target llama-server llama-perplexity
```

### Run with `--tartib` (16 GB VRAM / 32 GB RAM)

Use with any Shura Tartib (`S2-PACK`) GGUF — no manual environment variables or external `hot_map` files required:

```bash
./build-hip/bin/llama-server \
  --tartib \
  -m Qwen4-35B-A3B-UD-IQ4_XS-S2PACK-00001-of-00002.gguf \
  --ple Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --mmproj mmproj-F16.gguf \
  -c 131072 --moe-cache-mib 5700 \
  --vram-governor --moe-cache-live-resize --vram-reserve-mib 1536 \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-ubatch 64 \
  -b 2048 -ub 2048 -ctk q5_0 -ctv q5_0 -t 6 -tb 6 --image-max-tokens 2048 \
  --host 127.0.0.1 --port 8080
```

- **6–8 GB VRAM GPUs:** lower `--moe-cache-mib` (e.g. `--moe-cache-mib 3000 -ub 512`) and omit `--mmproj` for text-only. Because `S2-PACK` stores experts hot-to-cold in every layer, shrinking `--moe-cache-mib` automatically keeps the hottest subset in VRAM.

## Limits

- **Primary measurements on AMD ROCm (`gfx1101`):** CUDA/Vulkan/SYCL/CPU builds are verified by CI compilation; `--vram-governor` requires Linux `amdgpu` sysfs (on other GPUs it safely disables itself).
- **Direct I/O (`--load-mode dio`):** Automatically enabled by `--tartib` on Linux; Windows/macOS use standard memory mapping.
- **Checkpoints under extreme zram pressure:** When host physical RAM is heavily compressed in `zram`, frequent server prompt checkpoints (`--ctx-checkpoints`) can stall `hipMemcpyAsync` D2H copies; `--ctx-checkpoints 0` avoids checkpoint D2H traffic during batch runs.

## Documentation

- [docs/SHURA.md](docs/SHURA.md) — detailed diff from upstream `llama.cpp` v1.0.0
- [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md) — original upstream `llama.cpp` README
- [touchpoints.toml](touchpoints.toml) — tracked upstream hook points (`scripts/shura-touchpoints.py`)

## Acknowledgements

Built upon **[llama.cpp](https://github.com/ggml-org/llama.cpp)** and **ggml**, with model support and weight ecosystem from **[Qwen](https://huggingface.co/Qwen)** and **[Unsloth](https://huggingface.co/unsloth)**. Earlier fork history derives from **[thecodacus/llama.cpp](https://github.com/thecodacus/llama.cpp)** and **[TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)** (see [NOTICE](NOTICE)).

## License

MIT, following upstream `llama.cpp` (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
