#!/usr/bin/env python3
"""CPU tests of shura-logp and cmp_logp.py on tiny random models (no GPU: the devices are hidden from every child process).

usage: test_shura_logp.py BIN_DIR MODEL.gguf [MODEL.gguf ...] [--rocm DIR] [--work DIR]

BIN_DIR holds shura-logp and llama-perplexity with their libraries. Tiny models: test-llama-archs -a qwen35moe -o DIR.
The NaN test needs gguf-py of this tree (and numpy).
"""
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "gguf-py"))
FAILED = []


def check(name, ok, detail=""):
    print(("ok     " if ok else "FAILED ") + name + (f": {detail}" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def main():
    args = sys.argv[1:]
    opt = {"--rocm": str(Path.home() / "rocm-10.2.0"), "--work": None}
    for key in opt:
        if key in args:
            i = args.index(key)
            opt[key] = args[i + 1]
            del args[i:i + 2]
    if len(args) < 2:
        sys.exit(__doc__)
    bins, models = Path(args[0]).resolve(), [Path(m).resolve() for m in args[1:]]
    work = Path(tempfile.mkdtemp(prefix="logp-test-", dir=opt["--work"] or "/dev/shm"))
    env = dict(os.environ, HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
               LD_LIBRARY_PATH=f"{bins}:{opt['--rocm']}/lib")

    # a long enough text: the dummy tokenizer of the tiny models makes one token of a few characters
    text = "".join(f"line {i}: the quick brown fox jumps over the lazy dog, {i * 7919 % 1000} times.\n" for i in range(200))
    (work / "text.txt").write_text(text)
    ids = [(i * 37 + 5) % 128 for i in range(90)]
    units = [
        {"id": "ids", "slice": "a", "prompt": ids[:60], "target": ids[60:66]},
        {"id": "ids-last", "slice": "a", "prompt": ids[:20], "target": ids[20:25]},
        {"id": "str", "slice": "b", "prompt": "the quick brown fox", "target": " jumps over the lazy dog"},
        {"id": "long", "slice": "c", "text_file": "text.txt", "window": 128, "score_from": 64},
        {"id": "all", "slice": "c", "text_file": "text.txt", "window": 128, "offset": 32},
    ]

    def write(name, us):
        (work / name).write_text("".join(json.dumps(u) + "\n" for u in us))

    def logp(model, inp, out, extra=(), ub="32", expect=0):
        cmd = [str(bins / "shura-logp"), "--units", inp, "--out", out, "-m", str(model), "-c", "256", "-b", "64", "-ub", ub,
               "-ngl", "0", "-t", "2", "-tb", "2", *extra]
        p = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=120)
        if (p.returncode == 0) != (expect == 0):
            print(p.stderr[-3000:])
            raise AssertionError(f"shura-logp returned {p.returncode} for {out}")
        return p

    def read(name):
        return {u["id"]: u for u in (json.loads(l) for l in (work / name).read_text().splitlines()[1:])}

    def strip(name):
        return [{k: v for k, v in json.loads(l).items() if k != "seconds"} for l in (work / name).read_text().splitlines()]

    def cmp(a, b, th=None):
        cmd = [sys.executable, str(HERE / "cmp_logp.py"), a, b]
        if th is not None:
            (work / "th.json").write_text(json.dumps(th))
            cmd += ["--thresholds", "th.json"]
        return subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=120)

    write("u.jsonl", units)
    for model in models:
        m = model.stem
        print("==", m)
        logp(model, "u.jsonl", "a.jsonl")
        logp(model, "u.jsonl", "b.jsonl")
        a = read("a.jsonl")
        check(f"{m} two runs give the same units", strip("a.jsonl")[1:] == strip("b.jsonl")[1:])
        r = cmp("a.jsonl", "b.jsonl")
        check(f"{m} compare of a repeat: exit 0", r.returncode == 0, r.stdout[-300:] if r.returncode else "")
        check(f"{m} scored positions", [len(a[u["id"]]["pos"]) for u in units] == [6, 5, len(a["str"]["pos"]), 63, 127],
              str([len(a[u["id"]]["pos"]) for u in units]))
        check(f"{m} log probabilities are finite and not above 0",
              all(v is not None and v <= 1e-6 and math.isfinite(v) for u in a.values() for v in u["lp"]))
        check(f"{m} the 20 best are sorted and distinct",
              all(len(t) == 20 and len(set(t)) == 20 and p == sorted(p, reverse=True)
                  for u in a.values() for t, p in zip(u["top_id"], u["top_lp"])))

        # a replaced last target token: only its own log probability changes
        changed = json.loads(json.dumps(units))
        changed[0]["target"][-1] = (changed[0]["target"][-1] + 1) % 128
        changed[1]["target"][2] = (changed[1]["target"][2] + 1) % 128
        write("c.jsonl", changed)
        logp(model, "c.jsonl", "c-out.jsonl")
        c = read("c-out.jsonl")
        diff = [i for i, (x, y) in enumerate(zip(a["ids"]["lp"], c["ids"]["lp"])) if x != y]
        check(f"{m} last target token replaced: only its position differs", diff == [5] and a["ids"]["hash"] == c["ids"]["hash"],
              f"lp positions {diff}")
        same = [x == y for x, y in zip(a["ids-last"]["hash"], c["ids-last"]["hash"])]
        check(f"{m} middle target token replaced: rows up to its own are the same, later ones differ",
              same == [True, True, True, False, False], str(same))
        r = cmp("a.jsonl", "c-out.jsonl")
        check(f"{m} compare with other tokens: exit 2", r.returncode == 2, r.stderr[-200:])

        # the long text mode is one chunk of llama-perplexity
        p = subprocess.run([str(bins / "llama-perplexity"), "-m", str(model), "-f", "text.txt", "-c", "256", "-b", "64", "-ub", "32",
                            "--chunks", "1", "-ngl", "0", "-t", "2", "-tb", "2"], cwd=work, env=env, capture_output=True, text=True,
                           timeout=120)
        found = re.search(r"Final estimate: PPL = ([0-9.]+)", p.stdout + p.stderr)
        write("p.jsonl", [{"id": "p", "slice": "c", "text_file": "text.txt", "window": 256, "score_from": 128}])
        logp(model, "p.jsonl", "p-out.jsonl")
        lp = read("p-out.jsonl")["p"]["lp"]
        if found:
            d = -sum(lp) / len(lp) - math.log(float(found.group(1)))
            check(f"{m} long text against llama-perplexity", len(lp) == 127 and abs(d) < 1e-4, f"{len(lp)} positions, per token {d:+.2e}")
        else:
            check(f"{m} long text against llama-perplexity", False, "no PPL: " + (p.stdout + p.stderr)[-500:])

        # resume: a torn last line is dropped and the result is the same file
        data = (work / "a.jsonl").read_bytes().split(b"\n")
        (work / "r.jsonl").write_bytes(b"\n".join(data[:3]) + b"\n" + data[3][: len(data[3]) // 2])
        r = cmp("a.jsonl", "r.jsonl")
        check(f"{m} compare with a torn file: exit 2", r.returncode == 2, r.stderr[-200:])
        (work / "r.jsonl").unlink()
        logp(model, "u.jsonl", "r.jsonl")
        whole = strip("r.jsonl")
        data = (work / "r.jsonl").read_bytes().split(b"\n")
        (work / "r.jsonl").write_bytes(b"\n".join(data[:3]) + b"\n" + data[3][: len(data[3]) // 2])
        p = logp(model, "u.jsonl", "r.jsonl")
        check(f"{m} resumed run gives the same file and skips the finished units",
              strip("r.jsonl") == whole and "unit 3/5" in p.stderr and "unit 2/5" not in p.stderr)
        logp(model, "u.jsonl", "r.jsonl", ub="16", expect=1)
        check(f"{m} resume with other options is refused", strip("r.jsonl") == whole)

        # other sets of units
        write("fewer.jsonl", units[:3])
        logp(model, "fewer.jsonl", "f-out.jsonl")
        r = cmp("a.jsonl", "f-out.jsonl")
        check(f"{m} compare of different unit sets: exit 2", r.returncode == 2, r.stderr[-200:])

        # --reset seq keeps the data buffers; on a correct engine the answers are the same
        logp(model, "u.jsonl", "s.jsonl", extra=["--reset", "seq"])
        s = read("s.jsonl")
        check(f"{m} --reset seq: same rows as a full reset", all(a[k]["hash"] == s[k]["hash"] for k in a))

        data = (work / "s.jsonl").read_bytes().split(b"\n")
        seq_whole = strip("s.jsonl")
        (work / "s.jsonl").write_bytes(b"\n".join(data[:3]) + b"\n")
        p = logp(model, "u.jsonl", "s.jsonl", extra=["--reset", "seq"])
        check(f"{m} --reset seq resumed: same file, the finished units computed again for the history", strip("s.jsonl") == seq_whole)

        # --step: the decode path. Positions after the first scored one come one by one; a prompt of any length ends its batch there
        logp(model, "u.jsonl", "d.jsonl", extra=["--step", "1"])
        logp(model, "u.jsonl", "d7.jsonl", extra=["--step", "7"])
        d, d7 = read("d.jsonl"), read("d7.jsonl")
        check(f"{m} --step 1 and 7: same units and positions",
              all(d[k]["pos"] == a[k]["pos"] == d7[k]["pos"] and d[k]["tok"] == a[k]["tok"] and d[k]["n_input"] == a[k]["n_input"]
                  for k in a))
        for name in ("d.jsonl", "d7.jsonl"):
            r = cmp("a.jsonl", name, {"default": {"max_abs_dlp": 1e-3}})
            check(f"{m} {name}: step against batch within 1e-3", r.returncode == 0, r.stdout[-300:])
        head = json.loads((work / "d.jsonl").read_text().splitlines()[0])["header"]
        step_whole = strip("d.jsonl")
        check(f"{m} the header records the step", head["step"] == 1)
        logp(model, "u.jsonl", "d.jsonl", extra=["--step", "2"], expect=1)
        check(f"{m} resume with another step is refused", strip("d.jsonl") == step_whole)
        logp(model, "u.jsonl", "bad.jsonl", extra=["--step", "-1"], expect=1)

        # another ubatch: small differences allowed, thresholds decide
        logp(model, "u.jsonl", "ub.jsonl", ub="8")
        r = cmp("a.jsonl", "ub.jsonl", {"default": {"max_abs_dlp": 1e-3, "min_same_top1": 1.0}})
        check(f"{m} ubatch 8 against 32 within a loose threshold: exit 0", r.returncode == 0, r.stdout.splitlines()[-3] if r.returncode else "")
        u8 = read("ub.jsonl")
        n_diff = sum(x != y for k in a for x, y in zip(a[k]["hash"], u8[k]["hash"]))
        print(f"       (ubatch 8 against 32: {n_diff} rows differ in bytes)")
        r = cmp("a.jsonl", "c-out.jsonl", {"default": {"unknown": 1}})
        check(f"{m} unknown threshold key: exit 2", r.returncode == 2)

        # a known shift of the target log probabilities: the compare reports exactly it, thresholds on each side of it decide
        lines = [json.loads(l) for l in (work / "a.jsonl").read_text().splitlines()]
        for u in lines[1:]:
            if u["slice"] == "c":
                u["lp"] = [v - 0.01 for v in u["lp"]]
                u["hash"] = ["0" * 16 for _ in u["hash"]]
        (work / "shift.jsonl").write_text("".join(json.dumps(u) + "\n" for u in lines))
        r = cmp("a.jsonl", "shift.jsonl", {"default": {"bytes": True}, "slices": {"c": {"bytes": False, "min_mean_dlp": -0.002}}})
        rep = cmp("a.jsonl", "shift.jsonl")
        check(f"{m} shifted by -0.01: below min_mean_dlp -0.002 is exit 1", r.returncode == 1 and "c: min_mean_dlp: -0.01" in r.stdout,
              r.stdout[-300:])
        r = cmp("a.jsonl", "shift.jsonl", {"default": {"bytes": True}, "slices": {"c": {"bytes": False, "min_mean_dlp": -0.02,
                                                                                         "max_abs_dlp": 0.0101}}})
        check(f"{m} shifted by -0.01: within -0.02 is exit 0", r.returncode == 0, r.stdout[-300:])
        check(f"{m} without thresholds changed bytes are exit 1", rep.returncode == 1 and "bytes: " in rep.stdout, rep.stdout[-300:])
        # a noisy shift (mean -0.01, +-0.02 from block to block): the lower bound dlp - 3 se is stricter than the mean
        lines = [json.loads(l) for l in (work / "a.jsonl").read_text().splitlines()]
        for k, u in enumerate(x for x in lines[1:] if x["slice"] == "c"):
            u["lp"] = [v - 0.01 + (0.02 if k else -0.02) for v in u["lp"]]
        (work / "noisy.jsonl").write_text("".join(json.dumps(u) + "\n" for u in lines))
        r1 = cmp("a.jsonl", "noisy.jsonl", {"default": {"bytes": True}, "slices": {"c": {"bytes": False, "min_mean_dlp": -0.02}}})
        r2 = cmp("a.jsonl", "noisy.jsonl", {"default": {"bytes": True},
                                            "slices": {"c": {"bytes": False, "min_mean_dlp_lower": -0.02}}})
        check(f"{m} noisy shift: the mean passes, the lower bound does not",
              r1.returncode == 0 and r2.returncode == 1 and "c: min_mean_dlp_lower" in r2.stdout, r1.stdout[-300:] + r2.stdout[-300:])
        r = cmp("shift.jsonl", "a.jsonl", {"default": {"min_mean_dlp": -0.002}})
        check(f"{m} an improvement passes min_mean_dlp", r.returncode == 0, r.stdout[-300:])

        # NaN in one output weight: every row has it, the comparison is red
        import gguf

        bad = work / f"{m}-nan.gguf"
        bad.write_bytes(model.read_bytes())
        reader = gguf.GGUFReader(bad, "r+")
        names = [t.name for t in reader.tensors]
        tensor = next(t for t in reader.tensors if t.name == ("output.weight" if "output.weight" in names else "token_embd.weight"))
        tensor.data.reshape(-1)[0:1] = float("nan")
        tensor.data.flush()
        del reader, tensor
        logp(bad, "u.jsonl", "n.jsonl")
        n = read("n.jsonl")
        rows = sum(b > 0 for u in n.values() for b in u["bad"])
        check(f"{m} NaN weight: rows counted, probabilities null",
              rows > 0 and all((v is None) == (b > 0) for u in n.values() for v, b in zip(u["lp"], u["bad"])), f"{rows} bad rows")
        r = cmp("n.jsonl", "n.jsonl")
        check(f"{m} compare with NaN rows: exit 1 even against itself", r.returncode == 1, r.stdout[-300:])
        for f in work.glob("*.jsonl"):
            if f.name != "u.jsonl":
                f.unlink()

    # a real kill in the middle of a run, then a second run
    big = [{"id": f"u{i}", "slice": "k", "text_file": "text.txt", "window": 256, "offset": i} for i in range(300)]
    write("big.jsonl", big)
    cmd = [str(bins / "shura-logp"), "--units", "big.jsonl", "--out", "k.jsonl", "-m", str(models[0]), "-c", "256", "-b", "64", "-ub",
           "32", "-ngl", "0", "-t", "2", "-tb", "2"]
    p = subprocess.Popen(cmd, cwd=work, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out = work / "k.jsonl"
    t = time.time()
    while p.poll() is None and time.time() - t < 60 and not (out.exists() and out.read_bytes().count(b"\n") >= 20):
        time.sleep(0.02)
    killed = p.poll() is None
    if killed:
        p.send_signal(signal.SIGKILL)
    p.wait()
    n_before = out.read_bytes().count(b"\n") - 1
    p = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=120)
    got = strip("k.jsonl")
    check("killed in the middle and run again: all units once", killed and 0 < n_before < 300 and p.returncode == 0
          and sorted(u["id"] for u in got[1:]) == sorted(u["id"] for u in big), f"{n_before} units before the kill")

    for f in work.iterdir():
        f.unlink()
    work.rmdir()
    print("FAILED: " + ", ".join(FAILED) if FAILED else "all tests passed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
