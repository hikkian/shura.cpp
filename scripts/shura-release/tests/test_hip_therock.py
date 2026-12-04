"""The HIP release archive is built with AMD's TheRock ROCm 10.2.0 on Ubuntu 22.04, with the tested build's flags (HIP-REL)."""
import re
import sys
import unittest
from pathlib import Path

REL = Path(__file__).resolve().parents[1]
ROOT = REL.parents[1]
WF = ROOT / ".github" / "workflows" / "shura-release.yml"
sys.path.insert(0, str(REL))
from families import FAMILIES  # noqa: E402


def job_block(text, name):
    m = re.search(r"^  " + re.escape(name) + r":\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)", text, re.M | re.S)
    assert m, name
    return m.group(1)


def env_file():
    d = {}
    for line in (REL / "rocm-therock.env").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            k, v = line.split("=", 1)
            d[k] = v
    return d


class HipTheRock(unittest.TestCase):
    def test_pin_env(self):
        e = env_file()
        self.assertEqual(e["THEROCK_VERSION"], "10.2.0")
        self.assertRegex(e["THEROCK_URL"], r"^https://stable\.repo\.amd\.com/rocm/core/tarball/therock-dist-linux-gfx110X-all-10\.2\.0\.tar\.gz$")

    def test_pinned_files(self):
        lines = (REL / "rocm-therock.sha256").read_text(encoding="utf-8").splitlines()
        paths = []
        for line in lines:
            m = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
            self.assertTrue(m, line)
            paths.append(m[2])
        for want in (".info/version", "lib/llvm/bin/clang-24", "bin/hipconfig"):
            self.assertIn(want, paths)
        for prefix in ("lib/libamdhip64.so.7.", "lib/librocblas.so.", "lib/libhipblas.so.", "lib/libhipblaslt.so."):
            self.assertTrue(any(p.startswith(prefix) for p in paths), prefix)

    def test_family_matches_installer(self):
        f = FAMILIES["hip"]
        self.assertEqual(f["gpu_targets"], ["gfx1101"])                       # installer RELEASE_HIP_TARGETS
        self.assertEqual(f["runtime"], {"rocm_min": "10.2", "rocm_max": "10.99"})   # installer RELEASE_HIP_ROCM
        self.assertEqual(f["rocm_major"], int(f["runtime"]["rocm_min"].split(".")[0]))

    def test_ci_build_checks_pins_before_build(self):
        text = (REL / "ci-build.sh").read_text(encoding="utf-8")
        for s in ('. "$here/rocm-therock.env"', 'sha256sum -c --strict "$here/rocm-therock.sha256"', '"$THEROCK_VERSION"'):
            self.assertIn(s, text)
            self.assertLess(text.index(s), text.index('"$here/build.sh"'))
        self.assertNotIn("rocblas-dev", text)            # no distro ROCm packages next to TheRock
        self.assertIn('"rocm_major": int(rocm_version.split(".")[0])', text)

    def test_build_has_the_tested_flags(self):
        text = (REL / "build.sh").read_text(encoding="utf-8")
        hip = text[text.index("  hip)\n    flags+="):text.index("  cuda)\n    flags+=")]
        for flag in ("-DGGML_HIP_NO_VMM=ON", "-DGGML_HIP_GRAPHS=ON", "-DGGML_CUDA_FA_ALL_QUANTS=OFF",
                     "-DGGML_CUDA_FA_QUANTS=q8_0-q8_0;f16-f16;q5_0-q5_0;q8_0-q5_0", "-DLLAMA_BUILD_MTMD=ON"):
            self.assertIn(flag, hip)

    def test_workflow_releases_hip(self):
        text = WF.read_text(encoding="utf-8")
        hip = job_block(text, "build-hip")
        self.assertRegex(hip, r"image: ubuntu:22\.04@sha256:[0-9a-f]{64}")
        self.assertIn("name: shura-release-hip", hip)
        self.assertNotIn("ci-only-hip", text)
        for job in ("attest", "draft-release"):
            self.assertIn("build-hip", job_block(text, job).split("steps:")[0], job)
        self.assertIn("needs.build-hip.result == 'success'", job_block(text, "attest"))


if __name__ == "__main__":
    unittest.main()
