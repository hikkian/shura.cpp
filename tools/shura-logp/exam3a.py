#!/usr/bin/env python3
"""Exam 3, tier A: the same input computed along different paths must give the same output. One script, one table.

usage: exam3a.py --bin CAND_BIN_DIR [--ref REF_BIN_DIR] [--env K=V ...] [--only A1,A5] [--parts loop-ram] [--deep]
                 [--tests TEST_BIN_DIR] [--switch K=V:bytes|round] [--tag NAME] [--thresholds F.json]
                 [--calibrate] [--recalibrate]

Rows (green / red / not checked):
  A1  server: a request in a fresh server against the same request after another one (shorter, longer);
      A1k the same with SHURA_KV_ZERO_REMOVED=0, so that the kernels are checked and not only the zeroing patch
  A2  two texts with a common start that ends at a position not divisible by 4: equal bytes on the common positions
  A3  server: a request twice, with the prompt cache against a full read; a request restored from the checkpoint of another
      text with the same start against a fresh read with the same piece borders (172 | 1196 | 1200); two processes;
      the same tokens with other output positions. Comparisons across different piece borders are not A3: a Qwen4 answer
      depends on the borders by itself (chunked recurrent scan, MoE kernels by batch size), see the -ub control.
  A4  one prompt read with ubatches 64 / 256 / 1024
  A5  experts on the CPU against the GPU, expert cache on / off, a loop layer in host memory, expert prefetch 0 / 3
  A6  the fast attention kernel against the tile kernel at 1k and 28k (100k with --deep), the log must name both kernels
  A7  no NaN or Inf in any output of the rows above
  A8  node tests built from the candidate tree (--tests); a missing test is "not checked", never "green"
Only with --deep: A1 with the other two request lengths, the one-token pairs of A5, A6 at 100k, test-backend-ops in A8.

"Bytes" rows need equal hashes of the logits rows (server: the same 20 best tokens with the same probabilities at every
position). "Rounding" rows compare the mean divergence, the share of equal most probable tokens and the mean shift of
the right token's log probability with thresholds measured on a reference build: --ref REF (measures the missing ones)
or --calibrate (the candidate is the reference). A threshold is twice the measured value, with a floor; it belongs to
its input, flags and model file (otherwise the row is "not checked") and is never replaced without --recalibrate. The
paths themselves differ by rounding, so these rows catch gross errors only; they do not measure how accurate a path is.
A pair whose two sides are one and the same run is "not checked".

exit code: 0 all green, 1 something red, 2 nothing red but something not checked.

Every GPU process runs one after another. Run the script only under the GPU hold and the guard.
Finished parts are not computed again: they are keyed by the hashes of the binaries, the flags, the environment and
the input.
"""

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cmp_logp  # noqa: E402

HOME = Path.home()
STAND = HOME / "Desktop/AI/reports/exam3"
ROWS = ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]
GREEN, RED, SKIP = "зелёный", "красный", "не проверено"
KL_FLOOR, MISMATCH_FLOOR, DLP_FLOOR, MARGIN = 1e-5, 0.002, 0.002, 2.0
PREFIX_K = [101, 350, 351, 353, 1027, 2051]
# The server reads a prompt of n tokens in the pieces [0, n - ubatch - 4), [.., n - 4), [n - 4, n). A leak from cells
# beyond a piece (KVREAD1) needs a piece border that is not a multiple of 4, so (n - 4) % 4 must not be 0.
X_LENGTHS = [1202, 1201, 1203]  # the first one in the short set, the others with --deep
A5_PARTS = ["cpu-experts", "moe-cache", "loop-ram", "prefetch", "prefetch-ub64", "step"]


def say(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def mem_available_gib():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1048576
    return 0.0


def wait_for_ram(need, limit=1800):
    start = time.time()
    while mem_available_gib() < need:
        if time.time() - start > limit:
            raise SystemExit(f"MemAvailable stayed under {need} GiB for {limit} s")
        time.sleep(10)


class Matrix:
    def __init__(self, args):
        self.args = args
        self.rocm = Path(args.rocm)
        self.cache = Path(args.work) / "cache"
        self.log_dir = Path(args.out) / "log" / args.tag
        self.cache.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.profile_flags, self.profile_env, self.model = self.profile()
        self.extra_env = dict(kv.split("=", 1) for kv in args.env)
        self.rows = []  # {"row", "name", "status", "value", "threshold", "note"}
        self.bad = {}  # run name -> rows with NaN/Inf
        self.measured = {}  # pair id -> measured metrics (for the thresholds)
        self.hashes = {}
        self.switches = {}
        self.gpu_seconds = 0.0
        self.thresholds = {}
        if Path(args.thresholds).exists():
            self.thresholds = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))

    # ---------------------------------------------------------------- environment, keys

    def profile(self):
        text = subprocess.run([sys.executable, self.args.livecfg], capture_output=True, text=True, check=True).stdout
        flags, env, model = None, {}, None
        for line in text.splitlines():
            if line.startswith("LIVE_FLAGS=("):
                flags = shlex.split(line[len("LIVE_FLAGS=(") : -1])
            elif line.startswith("LIVE_MODEL="):
                model = shlex.split(line.split("=", 1)[1])[0]
            elif line.startswith("export "):
                key, value = line[len("export ") :].split("=", 1)
                env[key] = shlex.split(value)[0] if value else ""
        if not flags or not model:
            raise SystemExit("cannot read the live profile")
        return flags, env, model

    def env(self, bindir, extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SHURA_", "GGML_"))}
        env.update(self.profile_env)
        env.update(ROCM_PATH=str(self.rocm), HIP_PATH=str(self.rocm), LD_LIBRARY_PATH=f"{bindir}:{self.rocm}/lib")
        env.update(self.extra_env)
        env.update(extra)
        return env

    def key_env(self, env):
        keyed = {
            k: v
            for k, v in sorted(env.items())
            if k.startswith(("SHURA_", "GGML_", "GPU_", "HSA_", "ROC")) or k == "LD_LIBRARY_PATH"
        }
        if keyed.get("GGML_SCHED_PREFETCH_EXPERTS") == "0":  # the engine reads unset and 0 the same way
            del keyed["GGML_SCHED_PREFETCH_EXPERTS"]
        return keyed

    def has_switch(self, name):
        """is this environment switch named in the candidate's binaries? A switch that is not there changes nothing"""
        if name not in self.switches:
            d = Path(self.args.bin)
            files = {p.resolve() for p in d.glob("*.so*")} | (
                {d / "llama-server"} if (d / "llama-server").exists() else set()
            )
            self.switches[name] = any(name.encode() in f.read_bytes() for f in files)
        return self.switches[name]

    def file_hash(self, path):
        path = str(Path(path).resolve())
        if path not in self.hashes:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                while chunk := f.read(1 << 22):
                    h.update(chunk)
            self.hashes[path] = h.hexdigest()[:16]
        return self.hashes[path]

    def bin_hash(self, bindir, exe=None):
        files = sorted({p.resolve() for p in Path(bindir).glob("*.so*")})
        if exe:
            files.append(Path(exe).resolve())
        return hashlib.sha256(" ".join(f"{p.name}:{self.file_hash(p)}" for p in files).encode()).hexdigest()[:16]

    def key(self, *parts):
        return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]

    def flags(self, change=None):
        flags = list(self.profile_flags)
        for name, value in (change or {}).items():
            if name not in flags:
                raise ValueError(f"the profile has no {name}")
            flags[flags.index(name) + 1] = value
        return flags

    # ---------------------------------------------------------------- shura-logp

    def logp(self, name, units, ub=1024, ctx=8192, change=None, env=None, bindir=None, more=(), salt=""):
        """runs shura-logp (or takes the finished output from the cache) and returns (path, log path)"""
        bindir = bindir or self.args.bin
        e = self.env(bindir, env or {})
        # -b as small as the ubatch allows (1024): the host buffer for the logits of one batch is 0.8 GiB per 1024 tokens
        flags = ["-m", self.model, *self.flags(change), "-c", str(ctx), "-b", str(max(ub, 1024)), "-ub", str(ub), *more]
        body = "".join(json.dumps(u, ensure_ascii=False) + "\n" for u in units)
        texts = sorted({u["text_file"] for u in units if "text_file" in u})
        k = self.key(
            "logp",
            self.bin_hash(bindir),
            self.file_hash(self.args.logp),
            flags,
            self.key_env(e),
            body,
            [self.file_hash(t) for t in texts],
            salt,
        )
        out, log, unit_file = self.cache / f"{k}.jsonl", self.cache / f"{k}.log", self.cache / f"{k}.units.jsonl"
        link = self.log_dir / f"{name}.log"
        try:
            _, done = cmp_logp.load(out)
            say(f"{name}: from the cache ({out.name})")
        except (OSError, cmp_logp.Incomparable, ValueError):
            unit_file.write_text(body, encoding="utf-8")
            wait_for_ram(self.args.min_ram)
            say(f"{name}: running")
            t = time.time()
            with open(log, "ab") as f:
                rc = subprocess.run(
                    [self.args.logp, "--units", str(unit_file), "--out", str(out), *flags],
                    env=e,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    timeout=1800,
                ).returncode
            self.gpu_seconds += time.time() - t
            say(f"{name}: rc={rc}, {time.time() - t:.0f} s")
            time.sleep(3)
            if rc != 0:
                link.write_bytes(log.read_bytes())
                raise RuntimeError(f"{name}: shura-logp ended with {rc}, log {link}") from None
            _, done = cmp_logp.load(out)
        if log.exists():
            link.write_bytes(log.read_bytes())
        self.bad[name] = sum(1 for u in done.values() for b in u["bad"] if b)
        return str(out), str(link)

    @staticmethod
    def units_of(path):
        return cmp_logp.load(path)[1]

    # ---------------------------------------------------------------- rows

    def add(self, row, name, status, value="", threshold="", note=""):
        self.rows.append({"row": row, "name": name, "status": status, "value": value, "threshold": threshold, "note": note})
        say(f"  {row} {name}: {status} {value} {note}")

    def bytes_row(self, row, name, differing, total, note=""):
        if total == 0:
            self.add(row, name, SKIP, note="nothing to compare")
            return
        self.add(row, name, GREEN if differing == 0 else RED, f"{differing} из {total} позиций отличаются", "байты", note)

    def same_run(self, row, name, a, b):
        if Path(a).resolve() != Path(b).resolve():
            return False
        self.add(row, name, SKIP, note="обе стороны — один и тот же запуск (одни ключи, переменные и вход): проверка пустая")
        return True

    def bytes_pair(self, row, name, a, b, note=""):
        if self.same_run(row, name, a, b):
            return
        r = cmp_logp.compare(a, b, {"default": {"bytes": True}, "slices": {}})
        s = r["all"]
        extra = f"; NaN/Inf {s['bad_a']}/{s['bad_b']}" if s["bad_a"] or s["bad_b"] else ""
        self.bytes_row(row, name, s["positions"] - s["equal"], s["positions"], note + extra)

    def context(self, a, b):
        """what a threshold belongs to: the input, the flags (layout) of both sides, the model file; not the binaries"""
        ha, hb = cmp_logp.load(a)[0], cmp_logp.load(b)[0]
        model = Path(self.model)
        return self.key(ha["input_hash"], ha["argv"], hb["argv"], model.name, model.stat().st_size)

    def rounding_pair(self, row, name, pair, a, b, note=""):
        if self.same_run(row, name, a, b):
            return
        r = cmp_logp.compare(a, b, {"default": {"bytes": False}, "slices": {}})
        slices = list(r["slices"].values())
        kl = max((s["mean_kl"] or 0.0) for s in slices)
        mismatch = max(1.0 - (s["same_top1"] if s["same_top1"] is not None else 0.0) for s in slices)
        worst = max(slices, key=lambda s: abs(s["mean_dlp"] or 0.0))
        dlp, se = worst["mean_dlp"] or 0.0, worst["se"]
        bad = max(r["all"]["bad_a"], r["all"]["bad_b"])
        m = {
            "mean_kl": kl,
            "top1_mismatch": mismatch,
            "abs_mean_dlp": abs(dlp),
            "bad": bad,
            "equal": r["all"]["equal"],
            "positions": r["all"]["positions"],
            "context": self.context(a, b),
        }
        self.measured[pair] = m
        value = (
            f"KL {kl:.2g}, другой top-1 {100 * mismatch:.2f} %, dlp {dlp:+.2g} ± {se or 0.0:.2g}, "
            f"равных {m['equal']}/{m['positions']}"
        )
        if bad:
            self.add(row, name, RED, value + f", NaN/Inf {bad}", "NaN нет", note)
            return
        th = self.thresholds.get("pairs", {}).get(pair)
        notes = [note] if note else []
        if th is None and self.args.calibrate:
            th = dict(self.threshold_from(m), measured=m, context=m["context"], ref_hash=self.bin_hash(self.args.bin))
        if th is None:
            self.add(row, name, SKIP, value, "порога нет", "; ".join(["нет замера опорной сборки", *notes]))
            return
        if th.get("context") != m["context"]:
            self.add(
                row,
                name,
                SKIP,
                value,
                "порог от другого случая",
                "; ".join(["порог измерен в другой раскладке или на другом входе", *notes]),
            )
            return
        if th.get("ref_hash") == self.bin_hash(self.args.bin):
            notes.append("калибровка: порог измерен на этой же сборке")
        if th["measured"]["equal"] == th["measured"]["positions"]:
            notes.append("на опорной — байты")
        ok = kl <= th["max_mean_kl"] and mismatch <= th["max_top1_mismatch"] and abs(dlp) <= th["max_abs_mean_dlp"]
        limit = (
            f"KL ≤ {th['max_mean_kl']:.2g}, top-1 ≤ {100 * th['max_top1_mismatch']:.2f} %, "
            f"|dlp| ≤ {th['max_abs_mean_dlp']:.2g}"
        )
        self.add(row, name, GREEN if ok else RED, value, limit, "; ".join(notes))

    @staticmethod
    def threshold_from(m):
        return {
            "max_mean_kl": max(MARGIN * m["mean_kl"], KL_FLOOR),
            "max_top1_mismatch": max(MARGIN * m["top1_mismatch"], MISMATCH_FLOOR),
            "max_abs_mean_dlp": max(MARGIN * m["abs_mean_dlp"], DLP_FLOOR),
        }

    def subset(self, source, ids):
        """a copy of an output file with only these units"""
        header, units = cmp_logp.load(source)
        path = self.cache / f"sub-{self.key(source, ids)}.jsonl"
        lines = [{"header": dict(header, n_units=len(ids))}] + [units[i] for i in ids]
        path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
        return str(path)

    # ---------------------------------------------------------------- units

    def core_units(self):
        t = Path(self.args.texts)
        return [
            {"id": "w-code", "slice": "code", "text_file": str(t / "code.txt"), "window": 4096},
            {"id": "w-ru", "slice": "ru", "text_file": str(t / "ru.txt"), "window": 2048},
            {"id": "p-code", "slice": "prefill-code", "text_file": str(t / "code.txt"), "window": 4096, "score_from": 2048},
            {"id": "p-long", "slice": "prefill-long", "text_file": str(t / "long.txt"), "window": 6144, "score_from": 5120},
        ]

    def base(self, bindir=None, name="base"):
        return self.logp(name, self.core_units(), bindir=bindir)[0]

    def tokens(self):
        u = self.units_of(self.base())
        return u["w-code"]["tok"], u["w-ru"]["tok"]

    # ---------------------------------------------------------------- A2, A3 (logp), A4, A5, A6

    def row_a2(self):
        code, ru = self.tokens()
        units = []
        for k in PREFIX_K:
            for side, tail in (("a", code[k : k + 200]), ("b", ru[:200])):
                seq = code[:k] + tail  # the first k tokens are the same on both sides
                units.append({"id": f"{side}-{k}", "slice": "prefix", "prompt": seq[:1], "target": seq[1:]})
        u = self.units_of(self.logp("a2", units)[0])
        for k in PREFIX_K:
            a, b = u[f"a-{k}"], u[f"b-{k}"]
            common = [i for i, p in enumerate(a["pos"]) if p < k]
            diff = [a["pos"][i] for i in common if a["hash"][i] != b["hash"][i]]
            later = sum(a["hash"][i] != b["hash"][i] for i in range(len(a["pos"])) if a["pos"][i] >= k)
            note = (f"первые отличия на {diff[:4]}; " if diff else "") + f"после границы отличаются {later} (должны)"
            if later == 0:
                self.add("A2", f"общее начало {k}", SKIP, note="хвосты не отличаются: проверка пустая")
                continue
            self.bytes_row("A2", f"общее начало {k} токенов", len(diff), len(common), note)

    def late_outputs(self, path, name, note=""):
        """the same tokens: outputs for every position against outputs only from position 2048"""
        u = self.units_of(path)
        full, part = u["w-code"], u["p-code"]
        at = {p: h for p, h in zip(full["pos"], full["hash"])}
        diff = [p for p, h in zip(part["pos"], part["hash"]) if at[p] != h]
        notes = [x for x in (f"отличаются позиции {diff[:6]}" if diff else "", note) if x]
        self.bytes_row("A3", name, len(diff), len(part["pos"]), "; ".join(notes))

    def row_a3_logp(self):
        a = self.base()
        b = self.logp("base-again", self.core_units(), salt="second process")[0]
        self.bytes_pair("A3", "два процесса, тот же вход", a, b)
        name = "те же токены, выходы только со 2048-й позиции против всех"
        if not self.has_switch("SHURA_INK_LAST_ROWS"):
            self.late_outputs(a, name)
            return
        # with outputs missing, the last layer computes only the rows it needs: other kernels, other rounding (Fable)
        off = self.logp("base-lastrows0", self.core_units(), env={"SHURA_INK_LAST_ROWS": "0"})[0]
        self.late_outputs(off, name + ", SHURA_INK_LAST_ROWS=0")
        if not self.same_run("A3", "последний слой: только нужные строки против всех", off, a):
            ids = ["p-code", "p-long"]
            self.rounding_pair(
                "A3",
                "последний слой: только нужные строки против всех (чтение подсказки)",
                "A3.last-rows",
                self.subset(off, ids),
                self.subset(a, ids),
            )

    def row_a4(self):
        base = self.base()
        for ub in (256, 64):
            other = self.logp(f"ub{ub}", self.core_units(), ub=ub)[0]
            self.rounding_pair("A4", f"порция {ub} против 1024", f"A4.ub{ub}", base, other)

    def loop_layout(self):
        """loop layer 6 in host memory instead of layer 23: the same host memory and the same VRAM as the profile's layout"""
        flags = self.profile_flags
        ot = flags[flags.index("-ot") + 1] if "-ot" in flags else ""
        if "(0|1|2|3|4|5|18|" not in ot or "|23)" not in ot:
            return None
        return ot.replace("(0|1|2|3|4|5|18|", "(0|1|2|3|4|5|6|18|", 1).replace("|23)", ")", 1)

    def row_a5(self):
        base = self.base()
        core = self.core_units()
        wanted = self.args.parts or A5_PARTS

        def part(key, name, fn):
            if key not in wanted:
                self.add("A5", name, SKIP, note="не запрошена (--parts)")
                return
            try:
                fn()
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired, cmp_logp.Incomparable) as e:
                self.add("A5", name, RED, note=str(e))

        def run(name, **kw):
            return self.logp(name, kw.pop("units", core), **kw)[0]

        def cpu():
            self.rounding_pair(
                "A5",
                "эксперты на процессоре против карты",
                "A5.cpu-experts",
                base,
                run("cpu-experts", env={"GGML_OP_OFFLOAD_MIN_BATCH": "1000000"}),
            )

        # the cache size of the "on" side: EXAM_A5_CACHE_MIB (Qwen4 on a 16 GB card: 256; Inkling: 770)
        cache_mib = os.environ.get("EXAM_A5_CACHE_MIB", "770")

        def cache():
            self.rounding_pair(
                "A5",
                f"кэш экспертов {cache_mib} МиБ против 0",
                "A5.moe-cache",
                run("moe-cache0", change={"--moe-cache-mib": "0"}),
                run(f"moe-cache{cache_mib}", change={"--moe-cache-mib": cache_mib}),
            )

        def loop():
            name = "слой петли 6 в ОЗУ вместо слоя 23 против раскладки профиля"
            layout = self.loop_layout()
            if layout is None:
                self.add("A5", name, SKIP, note="не нашёл, как переставить слои в -ot профиля")
                return
            self.rounding_pair("A5", name, "A5.loop-ram", base, run("loop-ram", change={"-ot": layout}))

        def prefetch(ub):
            sides = [run(f"prefetch{n}-ub{ub}", ub=ub, env={"GGML_SCHED_PREFETCH_EXPERTS": str(n)}) for n in (0, 3)]
            self.bytes_pair("A5", f"предвыборка экспертов 3 против 0, ub {ub}", *sides)

        def step():
            t = Path(self.args.texts)
            units = [{"id": "step", "slice": "step", "text_file": str(t / "code.txt"), "window": 1536, "score_from": 1023}]
            one = {"units": units, "more": ("--step", "1")}
            self.bytes_pair("A5", "по одному токену: повтор", run("step", **one), run("step-again", salt="again", **one))
            self.rounding_pair(
                "A5",
                "по одному токену: кэш экспертов 770 МиБ против 0",
                "A5.step-moe-cache",
                run("step-cache0", change={"--moe-cache-mib": "0"}, **one),
                run("step-cache770", change={"--moe-cache-mib": "770"}, **one),
            )
            self.rounding_pair(
                "A5",
                "по одному токену: эксперты на процессоре против карты",
                "A5.step-cpu-experts",
                run("step-gpu-experts", env={"GGML_OP_OFFLOAD_MIN_BATCH": "1"}, **one),
                run("step-cpu-experts", env={"GGML_OP_OFFLOAD_MIN_BATCH": "1000000"}, **one),
            )

        part("cpu-experts", "эксперты на процессоре против карты", cpu)
        part("moe-cache", "кэш экспертов против без него", cache)
        part("loop-ram", "слой петли в ОЗУ против карты", loop)
        part("prefetch", "предвыборка 3 при ub 1024", lambda: prefetch(1024))
        part("prefetch-ub64", "предвыборка 3 при ub 64", lambda: prefetch(64))
        if self.args.deep:
            part("step", "пары по одному токену", step)
        else:
            self.add("A5", "пары по одному токену", SKIP, note="только с --deep")

    def row_a6(self):
        t = Path(self.args.texts)
        depths = [
            ("1k", {"id": "att-1k", "slice": "1k", "text_file": str(t / "code.txt"), "window": 1024}, 32768),
            (
                "28k",
                {"id": "att-28k", "slice": "28k", "text_file": str(t / "long.txt"), "window": 28672, "score_from": 27648},
                32768,
            ),
        ]
        if self.args.deep:
            depths.append(
                (
                    "100k",
                    {
                        "id": "att-100k",
                        "slice": "100k",
                        "text_file": str(t / "long.txt"),
                        "window": 100000,
                        "score_from": 98976,
                    },
                    102400,
                )
            )
        else:
            self.add("A6", "ядро внимания на 100k", SKIP, note="только с --deep")
        groups = {}
        for name, unit, ctx in depths:
            groups.setdefault(ctx, []).append((name, unit))
        for ctx, group in groups.items():
            units = [u for _, u in group]
            tile_env = {"SHURA_INK_FA_STRATA": "0", "SHURA_INK_FA_MMA": "0", "SHURA_FA_FORCE_TILE": "1"}  # Inkling / Qwen4
            # with -fit on, the memory probe builds a graph first with the log off,
            # and the one line that names the kernel is lost
            more = ("-lv", "4", "-fit", "off")
            fast, fast_log = self.logp(f"att-fast-{ctx}", units, ctx=ctx, more=more)
            tile, tile_log = self.logp(f"att-tile-{ctx}", units, ctx=ctx, env=tile_env, more=more)
            kernels = []
            for log in (fast_log, tile_log):
                m = re.search(r"batches >= 64: (\w+ kernel)", Path(log).read_text(encoding="utf-8", errors="replace"))
                kernels.append(m.group(1) if m else None)
            fu, tu = self.units_of(fast), self.units_of(tile)
            for name, unit in group:
                label = f"{name}: {kernels[0]} против {kernels[1]}"
                if None in kernels or kernels[0] == kernels[1]:
                    self.add("A6", label, SKIP, note="в логе не доказано, какие ядра считали")
                    continue
                one = [self.cache / f"a6-{self.key(fast, tile, name)}-{side}.jsonl" for side in "ab"]
                for path, source, units_ in zip(one, (fast, tile), (fu, tu)):
                    head = dict(cmp_logp.load(source)[0], n_units=1)
                    path.write_text(
                        json.dumps({"header": head}) + "\n" + json.dumps(units_[unit["id"]]) + "\n", encoding="utf-8"
                    )
                self.rounding_pair("A6", label, f"A6.{name}", str(one[0]), str(one[1]))
        name = "маска SHURA_INK_DMASK 1 против 0"
        if not self.has_switch("SHURA_INK_DMASK"):
            self.add("A6", name, SKIP, note="в сборке нет переключателя SHURA_INK_DMASK")
            return
        step_units = [{"id": "step", "slice": "step", "text_file": str(t / "code.txt"), "window": 1536, "score_from": 1023}]
        for label, units, more in (("пакетом", self.core_units(), ()), ("по токену", step_units, ("--step", "1"))):
            sides = [self.logp(f"dmask{v}-{len(more)}", units, env={"SHURA_INK_DMASK": v}, more=more)[0] for v in "10"]
            self.bytes_pair("A6", f"{name}, {label}", *sides)

    # ---------------------------------------------------------------- server rows A1, A3

    def server(self, name, env_extra, requests):
        """one fresh server, the requests one after another; returns [(response rows, cache_n)]"""
        bindir = self.args.bin
        exe = Path(bindir) / "llama-server"
        if not exe.exists():
            raise FileNotFoundError(f"no llama-server in {bindir}")
        e = self.env(bindir, env_extra)
        cmd = [
            str(exe),
            "-m",
            self.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.args.port),
            *self.flags(),
            "-c",
            "32768",
            "-np",
            "1",
            "-b",
            "2048",
            "-ub",
            "1024",
            "--cache-ram",
            "0",
            "--ctx-checkpoints",
            "4",
            "--no-webui",
            "--no-warmup",
        ]
        k = self.key("server", self.bin_hash(bindir, exe), cmd[1:], self.key_env(e), requests)
        out = self.cache / f"{k}.server.json"
        if out.exists():
            say(f"{name}: from the cache ({out.name})")
            return json.loads(out.read_text())
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", self.args.port)) == 0:
                raise RuntimeError(f"port {self.args.port} is busy")
        wait_for_ram(self.args.min_ram)
        say(f"{name}: starting a server, {len(requests)} requests")
        libc = ctypes.CDLL(None)
        log = self.log_dir / f"{name}.log"
        t = time.time()
        results = []
        with open(log, "wb") as f:
            p = subprocess.Popen(
                cmd, env=e, stdout=f, stderr=subprocess.STDOUT, preexec_fn=lambda: libc.prctl(1, signal.SIGKILL)
            )
            try:
                base = f"http://127.0.0.1:{self.args.port}"
                for _ in range(900):
                    if p.poll() is not None:
                        raise RuntimeError(f"{name}: the server exited with {p.returncode}, log {log}")
                    try:
                        if urllib.request.urlopen(base + "/health", timeout=2).status == 200:
                            break
                    except OSError:
                        time.sleep(1)
                else:
                    raise RuntimeError(f"{name}: the server did not become ready, log {log}")
                for body in requests:
                    req = urllib.request.Request(
                        base + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}
                    )
                    try:
                        r = json.load(urllib.request.urlopen(req, timeout=900))
                    except urllib.error.HTTPError as err:
                        raise RuntimeError(
                            f"{name}: {err.code} {err.read()[:300].decode(errors='replace')}, log {log}"
                        ) from None
                    rows = [
                        [(x.get("id"), x.get("logprob")) for x in t_.get("top_logprobs") or []]
                        for t_ in r.get("completion_probabilities") or []
                    ]
                    results.append(
                        {
                            "rows": rows,
                            "cache_n": (r.get("timings") or {}).get("cache_n"),
                            "prompt_n": (r.get("timings") or {}).get("prompt_n"),
                        }
                    )
            finally:
                p.terminate()
                try:
                    p.wait(60)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(30)
                self.gpu_seconds += time.time() - t
                time.sleep(3)
        say(f"{name}: {time.time() - t:.0f} s")
        out.write_text(json.dumps(results))
        return results

    def server_rows(self, row, name, ref, other, note=""):
        n = max(len(ref["rows"]), len(other["rows"]))
        if n == 0 or not all(ref["rows"]):
            self.add(row, name, SKIP, note="сервер не вернул вероятности")
            return
        diff = [
            i for i in range(n) if i >= len(ref["rows"]) or i >= len(other["rows"]) or ref["rows"][i] != other["rows"][i]
        ]
        bad = sum(1 for r in (ref, other) for pos in r["rows"] for _, lp in pos if lp is None or not math.isfinite(lp))
        self.bad[f"server {row} {name}"] = bad
        self.bytes_row(row, name, len(diff), n, (f"первое отличие на токене {diff[0]}; " if diff else "") + note)

    def server_requests(self, length):
        code, ru = self.tokens()
        if (length - 4) % 4 == 0:
            raise ValueError(
                f"a request of {length} tokens has piece borders at multiples of 4: the leak check would be blind"
            )

        def body(ids, n=48, cache=False):
            return {
                "prompt": ids,
                "n_predict": n,
                "temperature": 0,
                "top_k": 1,
                "seed": 1,
                "cache_prompt": cache,
                "n_probs": 20,
                "ignore_eos": True,
            }

        x = code[:length]
        short = body(ru[:517], 64)
        long_ = body((ru + code[length:])[:3000], 64)
        half = body(code[:600] + ru[600:1200], 16)
        return body, x, short, long_, half

    def row_a1(self, rows):
        want1, want3 = "A1" in rows, "A3" in rows
        code = self.tokens()[0] if want3 else None
        lengths = X_LENGTHS if want1 and self.args.deep else X_LENGTHS[:1]
        variants = [("A1", {}, "как есть")]
        if want1:
            variants.append(("A1k", {"SHURA_KV_ZERO_REMOVED": "0"}, "без обнуления ячеек"))
        for length in lengths:
            body, x, short, long_, half = self.server_requests(length)
            for row_name, env_extra, label in variants:
                requests = [body(x)] + ([short, body(x), long_, body(x)] if want1 else [])
                marks = len(requests)
                cache_rows = want3 and row_name == "A1" and length == lengths[0]
                if cache_rows:
                    # A3 "after another tail" (Opus 04.12): the restored request is compared with a fresh read that has the same
                    # piece borders. A fresh prompt of N tokens is read as N-4-ub | ub | 4 (server checkpoint offsets), so the
                    # 1200-token "half" leaves a checkpoint at 172, and the 1200-token request x1200 restored from it is read as
                    # 172 | 1196 | 1200 - the borders of its own fresh read. Byte equality is required.
                    x1200 = code[:len(half["prompt"])]
                    requests += [body(x), body(x), body(x, cache=True), body(x1200), half, body(x1200, cache=True)]
                try:
                    r = self.server(f"{row_name.lower()}-{length}", env_extra, requests)
                except (RuntimeError, OSError) as e:
                    self.add(row_name if want1 else "A3", f"сервер, {length} токенов, {label}", RED, note=str(e))
                    continue
                if want1:
                    self.server_rows(row_name, f"{length} токенов после короткого запроса, {label}", r[0], r[2])
                    self.server_rows(row_name, f"{length} токенов после длинного запроса, {label}", r[0], r[4])
                if cache_rows:
                    q = r[marks:]
                    self.server_rows("A3", "тот же запрос дважды подряд", q[0], q[1])
                    for i, ref, name in (
                        (2, 0, "повтор из кэша подсказки против полного чтения"),
                        (5, 3, "кэш после другого хвоста против свежего чтения с теми же границами порций"),
                    ):
                        if not q[i]["cache_n"]:
                            self.add("A3", name, SKIP, note="сервер ничего не взял из кэша: проверка пустая")
                            continue
                        self.server_rows("A3", name, q[ref], q[i], f"из кэша взято {q[i]['cache_n']} токенов")

    # ---------------------------------------------------------------- A8

    def row_a8(self):
        tests = [
            ("test-kvread", []),
            ("test-dmask", []),
            ("test-sched-loop-experts", []),
            ("test-backend-sched", []),
            ("test-backend-ops", ["-b", "ROCm0", "-o", "MUL_MAT_ID"]),
            ("test-backend-ops", ["-b", "ROCm0", "-o", "FLASH_ATTN_EXT"]),
        ]
        d = self.args.tests
        if not self.args.deep:  # the two operation tests take about 10 minutes of the GPU
            for op in ("MUL_MAT_ID", "FLASH_ATTN_EXT"):
                self.add("A8", f"test-backend-ops {op}", SKIP, note="только с --deep")
            tests = [t for t in tests if t[0] != "test-backend-ops"]
        for exe, argv in tests:
            label = " ".join([exe, *argv[-1:]])
            path = Path(d) / exe if d else None
            if not path or not path.exists():
                self.add("A8", label, SKIP, note="теста нет в сборке кандидата" if d else "не дана папка тестов (--tests)")
                continue
            e = self.env(d, {})
            k = self.key("test", self.bin_hash(d, path), argv, self.key_env(e))
            out = self.cache / f"{k}.test.json"
            if out.exists():
                res = json.loads(out.read_text())
                say(f"{label}: from the cache")
            else:
                wait_for_ram(self.args.min_ram)
                say(f"{label}: running")
                log = self.log_dir / (re.sub(r"\W+", "-", label) + ".log")
                t = time.time()
                with open(log, "wb") as f:
                    try:
                        rc = subprocess.run(
                            [str(path), *argv], env=e, stdout=f, stderr=subprocess.STDOUT, timeout=1200
                        ).returncode
                    except subprocess.TimeoutExpired:
                        rc = "timeout"
                self.gpu_seconds += time.time() - t
                res = {"rc": rc, "seconds": round(time.time() - t, 1), "log": str(log)}
                if rc != "timeout":
                    out.write_text(json.dumps(res))
            status = SKIP if res["rc"] == "timeout" else GREEN if res["rc"] == 0 else RED
            self.add("A8", label, status, f"код {res['rc']}, {res['seconds']} с", "код 0", res["log"])

    # ---------------------------------------------------------------- run

    def row_switches(self):
        for spec in self.args.switch:
            kv, mode = spec.rsplit(":", 1)
            key, value = kv.split("=", 1)
            name = f"переключатель {kv} против обычного"
            try:
                if not self.has_switch(key):
                    self.add("SW", name, SKIP, note=f"в сборке нет переключателя {key}")
                    continue
                other = self.logp(f"switch-{key}-{value}", self.core_units(), env={key: value})[0]
                if mode == "bytes":
                    self.bytes_pair("SW", name, self.base(), other)
                else:
                    self.rounding_pair("SW", name, f"SW.{kv}", self.base(), other)
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired, cmp_logp.Incomparable) as e:
                self.add("SW", name, RED, note=str(e))

    def reference(self):
        ref = Matrix(
            argparse.Namespace(
                **dict(vars(self.args), bin=self.args.ref, ref=None, calibrate=True, env=[], tag=self.args.tag + "-ref")
            )
        )
        ref.hashes = self.hashes
        return ref

    def calibrate_from_ref(self, rows):
        """measures on the reference build the thresholds that the file does not have yet"""
        ref = self.reference()
        say("measuring the thresholds on the reference build")
        for row, fn in (("A3", ref.row_a3_logp), ("A4", ref.row_a4), ("A5", ref.row_a5), ("A6", ref.row_a6)):
            if row in rows:
                fn()
        if self.args.switch:
            ref.row_switches()
        ref.write_thresholds()
        self.thresholds = ref.thresholds
        self.gpu_seconds += ref.gpu_seconds

    def row_ref(self):
        """candidate against reference along the main path: equal bytes mean that the arithmetic did not change"""
        ref = self.reference()
        a, b = ref.base(), self.base()
        self.gpu_seconds += ref.gpu_seconds
        name = "кандидат против опорной, основной путь"
        if Path(a).resolve() == Path(b).resolve():
            self.add("REF", name, SKIP, note="кандидат и опорная — одна сборка с одними переменными")
            return
        r = cmp_logp.compare(a, b, {"default": {"bytes": False}, "slices": {}})["all"]
        value = f"равных {r['equal']}/{r['positions']}, KL {r['mean_kl'] or 0:.2g}, dlp {r['mean_dlp'] or 0:+.2g}"
        if r["equal"] == r["positions"]:
            self.add("REF", name, GREEN, value, "байты", "арифметика не менялась")
        else:
            self.add("REF", name, SKIP, value, "", "арифметика другая: решает ярус Б")

    def write_thresholds(self):
        """adds the missing thresholds; an existing one is replaced only with --recalibrate and is kept in its history"""
        data = self.thresholds or {}
        data["comment"] = (
            f"rounding thresholds of exam3a.py: {MARGIN} x the value measured on the reference build, floors mean KL "
            f"{KL_FLOOR}, top-1 mismatch {MISMATCH_FLOOR}, |mean dlp| {DLP_FLOOR}"
        )
        pairs = data.setdefault("pairs", {})
        for pair, m in self.measured.items():
            if m["bad"]:
                say(f"thresholds: {pair} has NaN/Inf on the reference, not used")
                continue
            old = pairs.get(pair)
            if old and not self.args.recalibrate:
                continue
            pairs[pair] = dict(
                self.threshold_from(m),
                measured=m,
                context=m["context"],
                ref_bin=str(self.args.bin),
                ref_hash=self.bin_hash(self.args.bin),
                command=shlex.join(sys.argv),
                date=time.strftime("%Y-%m-%d %H:%M"),
                history=(old.get("history", []) + [{k: v for k, v in old.items() if k != "history"}]) if old else [],
            )
        self.thresholds = data
        Path(self.args.thresholds).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    def run(self):
        rows = self.args.rows
        start = time.time()
        if self.args.ref:
            self.calibrate_from_ref(rows)
        steps = []
        if "A1" in rows or "A3" in rows:
            steps.append(("A1", lambda: self.row_a1(rows)))
        if "A2" in rows:
            steps.append(("A2", self.row_a2))
        if "A5" in rows:
            steps.append(("A5", self.row_a5))
        if "A4" in rows:
            steps.append(("A4", self.row_a4))
        if "A3" in rows:
            steps.append(("A3", self.row_a3_logp))
        if "A8" in rows:
            steps.append(("A8", self.row_a8))
        if "A6" in rows:
            steps.append(("A6", self.row_a6))
        if self.args.switch:
            steps.append(("SW", self.row_switches))
        if self.args.ref:
            steps.append(("REF", self.row_ref))
        timing = {}
        for row, fn in steps:
            t, g = time.time(), self.gpu_seconds
            try:
                fn()
            except (RuntimeError, ValueError, OSError, KeyError, subprocess.TimeoutExpired, cmp_logp.Incomparable) as e:
                self.add(row, "строка не досчитана", RED, note=f"{type(e).__name__}: {e}")
            timing[row] = {"seconds": round(time.time() - t), "gpu_seconds": round(self.gpu_seconds - g)}
            self.save(timing, start)
        if "A7" in rows:
            total = sum(self.bad.values())
            where = ", ".join(f"{k}: {v}" for k, v in self.bad.items() if v)
            if not self.bad:
                self.add("A7", "не-числа и бесконечности", SKIP, note="ни одной посчитанной строки")
            else:
                self.add(
                    "A7",
                    "не-числа и бесконечности",
                    GREEN if total == 0 else RED,
                    f"{total} строк в {len(self.bad)} прогонах",
                    "0",
                    where,
                )
        for row in ROWS:
            if row not in rows:
                self.add(row, "—", SKIP, note="не запрошена (--only)")
        if self.args.calibrate:
            self.write_thresholds()
        self.save(timing, start)
        return self.table(timing, start)

    def save(self, timing, start):
        data = {
            "bin": str(self.args.bin),
            "bin_hash": self.bin_hash(self.args.bin),
            "ref": self.args.ref,
            "env": self.args.env,
            "argv": sys.argv,
            "rows": self.rows,
            "measured": self.measured,
            "nan_rows": self.bad,
            "timing": timing,
            "seconds": round(time.time() - start),
            "gpu_seconds": round(self.gpu_seconds),
            "thresholds": self.args.thresholds,
        }
        path = Path(self.args.out) / f"{self.args.tag}.json"
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    def table(self, timing, start):
        order = {r: i for i, r in enumerate(["A1", "A1k", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "SW", "REF"])}
        print("\n| № | проверка | ответ | число | порог | примечание |\n|---|---|---|---|---|---|")
        for r in sorted(self.rows, key=lambda r: order.get(r["row"], 99)):
            print(
                "| "
                + " | ".join(str(r[k]).replace("|", "\\|") for k in ("row", "name", "status", "value", "threshold", "note"))
                + " |"
            )
        red = sorted({r["row"] for r in self.rows if r["status"] == RED})
        skipped = sorted({r["row"] for r in self.rows if r["status"] == SKIP})
        print(f"\nbin {self.args.bin}")
        print(
            "время по строкам, с (из них карта): "
            + ", ".join(f"{k} {v['seconds']} ({v['gpu_seconds']})" for k, v in timing.items())
        )
        print(
            f"всего {time.time() - start:.0f} с, карта {self.gpu_seconds:.0f} с; "
            f"json: {Path(self.args.out) / (self.args.tag + '.json')}"
        )
        print(f"красные: {', '.join(red) or 'нет'}; не проверено: {', '.join(skipped) or 'нет'}")
        return 1 if red else (2 if skipped else 0)


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bin", required=True, help="bin directory of the candidate build (libraries and llama-server)")
    p.add_argument("--ref", help="bin directory of the reference build for the rounding thresholds")
    p.add_argument("--env", action="append", default=[], metavar="K=V", help="environment for every run of the candidate")
    p.add_argument("--only", help="rows, e.g. A1,A5")
    p.add_argument("--deep", action="store_true")
    p.add_argument("--tests", help="directory with the node test binaries built from the candidate tree")
    p.add_argument("--calibrate", action="store_true", help="the candidate is the reference: add its missing thresholds")
    p.add_argument(
        "--recalibrate", action="store_true", help="replace existing thresholds too (the old ones stay in history)"
    )
    p.add_argument("--parts", help=f"parts of A5: {','.join(A5_PARTS)}")
    p.add_argument(
        "--switch", action="append", default=[], metavar="K=V:bytes|round", help="one more row: K=V against the default"
    )
    p.add_argument("--tag", help="name of this run (default: the build directory)")
    p.add_argument("--thresholds", default=str(STAND / "thresholds.json"))
    p.add_argument("--out", default=str(STAND / "a"))
    p.add_argument("--work", default="/dev/shm/EXAM3/a")
    p.add_argument("--port", type=int, default=18317)
    p.add_argument(
        "--min-ram",
        type=float,
        default=13.0,
        help="MemAvailable (GiB) to wait for before every heavy process (about 8 are used, 6 must remain)",
    )
    p.add_argument("--rocm", default=str(HOME / "rocm-10.2.0"))
    p.add_argument("--logp", default=str(HERE.parent.parent / "build-hip/bin/shura-logp"))
    p.add_argument("--livecfg", default=str(STAND / "livecfg.py"))
    p.add_argument("--texts", default=str(STAND / "units"))
    a = p.parse_args(argv)
    a.bin = str(Path(a.bin).resolve())
    a.ref = str(Path(a.ref).resolve()) if a.ref else None
    a.tag = a.tag or Path(a.bin).parent.parent.name
    if a.port in (8080, 18090):
        p.error("ports 8080 and 18090 belong to the live system")
    names = a.only.upper().replace("А", "A").split(",") if a.only else ROWS
    unknown = [n for n in names if n not in ROWS]
    if unknown:
        p.error(f"unknown rows {unknown}")
    a.rows = names
    a.parts = a.parts.split(",") if a.parts else None
    if a.parts and set(a.parts) - set(A5_PARTS):
        p.error(f"unknown parts {sorted(set(a.parts) - set(A5_PARTS))}")
    if any(not re.fullmatch(r"[A-Za-z0-9_]+=[^:]*:(bytes|round)", s) for s in a.switch):
        p.error("--switch needs K=V:bytes or K=V:round")
    a.calibrate = a.calibrate or a.recalibrate
    if any("=" not in kv for kv in a.env):
        p.error("--env needs K=V")
    return a


if __name__ == "__main__":
    sys.exit(Matrix(parse(sys.argv[1:])).run())
