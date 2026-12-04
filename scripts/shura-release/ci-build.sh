#!/usr/bin/env bash
# ci-build.sh <family> <version>   - the whole job body of one family in the release workflow: deps, build, tests, package, check.
# Runs on a clean Ubuntu 22.04 runner, or in the pinned CUDA / Ubuntu container (as root). Env: OUT_DIR (default $SRC/out/<family>),
# SHURA_TINY_MODEL (optional). Network: apt, and the pinned vendor toolchains (Vulkan SDK, oneAPI, TheRock ROCm 10.2 for hip).
set -euo pipefail
fam="${1:?family}"; version="${2:?version}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$(cd "$here/../.." && pwd)"; export SRC
OUT_DIR="${OUT_DIR:-$SRC/out/$fam}"
mkdir -p "$OUT_DIR"
SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo"

export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update -qq
common=(build-essential cmake ninja-build git python3 python3-venv ca-certificates curl python3-tomli)
pkgs=("${common[@]}")
[ "$fam" = vulkan ] && pkgs+=(libvulkan1 spirv-headers)
$SUDO apt-get install -y --no-install-recommends "${pkgs[@]}"
$SUDO apt-get clean
$SUDO rm -rf /var/lib/apt/lists/*
dpkg-query -W -f='${Package}=${Version}\n' "${pkgs[@]}" > "$OUT_DIR/apt-versions.txt" || true

extra_libs=()
if [ "$fam" = hip ]; then
  # ROCm 10.2.0 from AMD's TheRock tarball (rocm-therock.env), not the distro packages: the release HIP archive must be built against
  # the ROCm the tested machine runs. Streamed (no tarball on the small disk) and unpacked without the parts a build never touches.
  # shellcheck disable=SC1091
  . "$here/rocm-therock.env"
  troot=/opt/therock; $SUDO mkdir -p "$troot"
  curl -fsSL --proto '=https' --tlsv1.2 -A "shura-release-ci/1.0" "$THEROCK_URL" \
    | tee >(sha256sum | sed "s|-\$|$(basename "$THEROCK_URL")|" > "$OUT_DIR/therock-tarball.sha256") \
    | $SUDO tar -xz -C "$troot" --exclude='libdevice_*.a' --exclude='libclang[A-Z]*.a' --exclude='libLLVM[A-Z]*.a' --exclude='liblld*.a' \
        --exclude='libgrpc*' --exclude='libMIOpen*' --exclude='miopen' --exclude='librpp*' --exclude='libFortran*' \
        --exclude='flang*' --exclude='bbc' --exclude='libMLIR*' --exclude='hipify-clang' --exclude='*rocshmem*' --exclude='libhiptensor*' \
        --exclude='rdc'
  for _ in $(seq 60); do [ -s "$OUT_DIR/therock-tarball.sha256" ] && break; sleep 1; done   # the hash runs in a process substitution
  [ -s "$OUT_DIR/therock-tarball.sha256" ] || { echo "no sha256 of the TheRock tarball" >&2; exit 1; }
  cat "$OUT_DIR/therock-tarball.sha256"
  info="$(find "$troot" -maxdepth 3 -path '*/.info/version' | head -n1)"
  [ -n "$info" ] || { echo "no .info/version in the TheRock tarball" >&2; exit 1; }
  ROCM_PATH="$(dirname "$(dirname "$info")")"
  # the pinned files must have the bytes of the tested machine's ROCm (sha256 taken there)
  (cd "$ROCM_PATH" && sha256sum -c --strict "$here/rocm-therock.sha256") || { echo "TheRock files differ from the tested ROCm" >&2; exit 1; }
  rocm_version="$(tr -d '[:space:]' < "$info")"
  [ "$rocm_version" = "$THEROCK_VERSION" ] || { echo "ROCm in the tarball is '$rocm_version', the pin is $THEROCK_VERSION" >&2; exit 1; }
  export ROCM_PATH HIP_PATH="$ROCM_PATH" CMAKE_PREFIX_PATH="$ROCM_PATH"
  PATH="$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH"; export PATH
  export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
fi
if [ "$fam" = cuda ]; then
  major="$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')"
  for l in libcudart libcublas libcublasLt; do extra_libs+=(--extra-lib "/usr/local/cuda/lib64/$l.so.$major"); done   # the link name: package.py ships the real file under it
fi

if [ "$fam" = vulkan ]; then
  # glslc is not an apt package on Ubuntu 22.04: take it from the LunarG Vulkan SDK archive pinned by size and SHA-256 (vulkan-sdk.env)
  # shellcheck disable=SC1091
  . "$here/vulkan-sdk.env"
  curl -fsSL --proto '=https' --tlsv1.2 -A "shura-release-ci/1.0" -o "$SRC/vulkan-sdk.tar.xz" "$VULKAN_SDK_URL"
  [ "$(stat -c %s "$SRC/vulkan-sdk.tar.xz")" = "$VULKAN_SDK_BYTES" ] || { echo "Vulkan SDK archive size does not match the pin" >&2; exit 1; }
  [ "$(sha256sum "$SRC/vulkan-sdk.tar.xz" | cut -d' ' -f1)" = "$VULKAN_SDK_SHA256" ] || { echo "Vulkan SDK archive checksum does not match the pin" >&2; exit 1; }
  mkdir -p "$SRC/vulkan-sdk"
  tar -xJf "$SRC/vulkan-sdk.tar.xz" -C "$SRC/vulkan-sdk" --strip-components=2 --wildcards "${VULKAN_SDK_VERSION}/x86_64/include/*" "${VULKAN_SDK_VERSION}/x86_64/bin/glslc"
  tar -xJf "$SRC/vulkan-sdk.tar.xz" -C "$SRC/vulkan-sdk" --strip-components=4 --wildcards "${VULKAN_SDK_VERSION}/x86_64/lib/VulkanLoader/lib/libvulkan.so*"
  rm -f "$SRC/vulkan-sdk.tar.xz"
  VULKAN_SDK="$SRC/vulkan-sdk"; export VULKAN_SDK
  PATH="$VULKAN_SDK/bin:$PATH"; export PATH
  test -f "$VULKAN_SDK/include/vulkan/vulkan.h" || { echo "Vulkan SDK headers are missing after unpacking" >&2; exit 1; }
  test -e "$VULKAN_SDK/lib/libvulkan.so" || { echo "libvulkan.so is missing after unpacking the Vulkan SDK" >&2; exit 1; }
  glslc --version >/dev/null || { echo "glslc from the Vulkan SDK does not run" >&2; exit 1; }
fi

if [ "$fam" = sycl ]; then
  # Intel Deep Learning Essentials, the offline installer the upstream release.yml uses (version in the URL), and Level Zero
  dle="https://registrationcenter-download.intel.com/akdlm/IRC_NAS/aef232d2-aac5-4cd6-bceb-911019bbb6a8/intel-deep-learning-essentials-2026.2.0.640_offline.sh"
  curl -fsSL --proto '=https' --tlsv1.2 -A "shura-release-ci/1.0" -o /tmp/dle.sh "$dle"
  sha256sum /tmp/dle.sh | tee "$OUT_DIR/intel-installer.sha256"
  $SUDO bash /tmp/dle.sh -s -a --silent --eula accept && rm -f /tmp/dle.sh
  # oneDNN is a separate installer (GGML_SYCL_DNN is on by default), the same one the upstream release.yml uses
  dnn="https://registrationcenter-download.intel.com/akdlm/IRC_NAS/46452a4a-7b7f-49f2-be4c-602a900180bb/intel-onednn-2026.1.0.625_offline.sh"
  curl -fsSL --proto '=https' --tlsv1.2 -A "shura-release-ci/1.0" -o /tmp/dnn.sh "$dnn"
  sha256sum /tmp/dnn.sh | tee -a "$OUT_DIR/intel-installer.sha256"
  $SUDO bash /tmp/dnn.sh -s -a --silent --eula accept && rm -f /tmp/dnn.sh
  ze=1.34.0
  for p in libze1 libze-dev; do
    curl -fsSL --proto '=https' --tlsv1.2 -o "/tmp/$p.deb" "https://github.com/oneapi-src/level-zero/releases/download/v$ze/${p}_$ze%2Bu22.04_amd64.deb"
  done
  $SUDO apt-get update -qq && $SUDO apt-get install -y /tmp/libze1.deb /tmp/libze-dev.deb
  set +u; . /opt/intel/oneapi/setvars.sh >/dev/null || true; set -u
  command -v icpx >/dev/null || { echo "icpx is missing after installing oneAPI" >&2; exit 1; }
fi

BUILD_DIR="$SRC/build-$fam"
BUILD_DIR="$BUILD_DIR" OUT="$OUT_DIR" "$here/build.sh" "$fam"

if [ "$fam" = cpu ]; then
  # our GPU-free tests are built once, in the CPU job only (the release build itself has LLAMA_BUILD_TESTS=OFF)
  cmake -S "$SRC" -B "$SRC/build-tests" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF
  cmake --build "$SRC/build-tests" -j "$(nproc)" --target test-vram-governor test-reasoning-effort
  export TESTS_BIN_DIR="$SRC/build-tests/bin"
fi

# built_with.json: every apt package this script installed, name -> version
python3 -B - "$OUT_DIR/built_with.json" "${pkgs[@]}" <<'PY'
import json, subprocess, sys
path, pkgs = sys.argv[1], sys.argv[2:]
bw = json.load(open(path))
apt = {}
for p in pkgs:
    r = subprocess.run(["dpkg-query", "-W", "-f=${Version}", p], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout:
        sys.exit(f"cannot read the installed version of {p}")
    apt[p] = r.stdout
bw["apt_packages"] = apt
json.dump(bw, open(path, "w"), indent=2)
PY

if [ "$fam" = vulkan ]; then
  # the pinned Vulkan SDK archive glslc came from (vulkan-sdk.env), recorded next to the apt packages
  python3 -B - "$OUT_DIR/built_with.json" "$VULKAN_SDK_VERSION" "$VULKAN_SDK_URL" "$VULKAN_SDK_SHA256" "$VULKAN_SDK_BYTES" <<'PY'
import json, sys
path, version, url, sha256, size = sys.argv[1:6]
bw = json.load(open(path))
bw["vulkan_sdk"] = {"version": version, "url": url, "sha256": sha256, "bytes": int(size)}
json.dump(bw, open(path, "w"), indent=2)
PY
fi

if [ "$fam" = hip ]; then
  # the soname libggml-hip.so was linked with is recorded next to the ROCm version it came from
  soname="$(readelf -d "$SRC/build-hip/bin/libggml-hip.so" | sed -n 's/.*NEEDED.*\[\(libamdhip64\.so\.[0-9][0-9]*\)\].*/\1/p' | head -n1)"
  [ -n "$soname" ] || { echo "libggml-hip.so has no NEEDED libamdhip64.so.N" >&2; exit 1; }
  python3 -B - "$OUT_DIR/built_with.json" "$soname" "$rocm_version" "$OUT_DIR/therock-tarball.sha256" <<'PY'
import json, sys
path, soname, rocm_version, tarsum = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
bw = json.load(open(path))
rt = bw.get("runtime") if isinstance(bw.get("runtime"), dict) else {}
# the major the installer compares with is the ROCm version (.info/version, 10 for TheRock 10.2); the HIP soname stays .so.7
rt.update({"rocm": rocm_version, "rocm_major": int(rocm_version.split(".")[0]), "rocm_soname": soname,
           "rocm_tarball_sha256": open(tarsum).read().split()[0]})
bw["runtime"] = rt
json.dump(bw, open(path, "w"), indent=2)
PY
fi

cpu_isa=""
if [ "$fam" = cpu ]; then
  cpu_isa="$(find "$SRC/build-cpu/bin" -name 'libggml-cpu-*.so' -printf '%f\n' | sed 's/^libggml-cpu-//; s/\.so$//' | sort | paste -sd,)"
fi

python3 -B "$here/package.py" --family "$fam" --version "$version" --bin-dir "$SRC/build-$fam/bin" --src "$SRC" \
  --built-with "$OUT_DIR/built_with.json" --out-dir "$OUT_DIR" --cpu-isa "$cpu_isa" "${extra_libs[@]}"

# the package is ready: free the disk (the build tree is large, the runner is small); built_with and cpu_isa were read above
rm -rf "$BUILD_DIR"

# the CPU job downloads the pinned tiny model (smoke-model.env) and checks it before the self-test in check.sh
if [ "$fam" = cpu ]; then
  # shellcheck disable=SC1091
  . "$here/smoke-model.env"
  mdir="$SRC/smoke-model"; mkdir -p "$mdir"
  curl -fsSL --proto '=https' --tlsv1.2 -A "shura-release-ci/1.0" -o "$mdir/$SMOKE_MODEL_NAME" "$SMOKE_MODEL_URL"
  echo "$SMOKE_MODEL_SHA256  $mdir/$SMOKE_MODEL_NAME" | sha256sum -c --status || { echo "smoke model checksum does not match the pin" >&2; exit 1; }
  export SHURA_TINY_MODEL="$mdir/$SMOKE_MODEL_NAME"
fi

archive="$OUT_DIR/shura-cpp-$version-$fam-linux-x86_64.tar.gz"
# the check unpacks on the disk of the work folder (the /dev/shm of a container job is only 64 MB)
WORK="$SRC/check-work"; export WORK
# temporary folders are removed on any exit (the exit code stays as it was)
trap 'rm -rf "$SRC/check-work" "$SRC/build-tests" "$SRC/smoke-model" "$SRC/vulkan-sdk"' EXIT
"$here/check.sh" "$fam" "$archive" "$OUT_DIR/check-report.txt" || { cat "$OUT_DIR/check-report.txt"; exit 1; }
cat "$OUT_DIR/check-report.txt"
