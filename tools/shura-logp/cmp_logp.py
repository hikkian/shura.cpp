#!/usr/bin/env python3
"""Compare two shura-logp outputs of the same units: A is the reference, B the candidate.

usage: cmp_logp.py A.jsonl B.jsonl [--thresholds F.json] [--json OUT.json] [--units]

exit code: 0 within the thresholds, 1 outside them, 2 the two files cannot be compared (different units, tokens or positions, a run
that did not finish, a broken file or thresholds file).

Per slice (and per unit with --units):
  equal      positions whose whole logits row has the same hash in A and B
  dlp        mean of (log probability of the target in B) - (in A) per position; negative = B finds the right answer less probable
  se         its standard error, bootstrap over units (over blocks of 256 positions for a slice with fewer than 10 units); it says
             how far the mean carries over to other texts, the measurement itself repeats exactly
  z          dlp / se
  |dlp|max   the largest absolute shift of the target's log probability
  kl20       divergence A || B over the distribution coarsened to (tokens in both top-20 lists, the target, everything else); this is
             a lower bound of the true divergence (mean and maximum over positions; "everything else" is floored at 1e-7, the
             precision of the written log probabilities)
  shift      the largest absolute log probability shift among those tokens
  top1       share of positions with the same most probable token
  bad A/B    positions with NaN or Inf in the logits row (their probabilities are not compared)

Thresholds: {"default": {...}, "slices": {"name": {...}}}, a slice entry overrides single keys of "default". Keys: bytes (true: every
hash equal), max_abs_dlp, max_abs_mean_dlp, min_mean_dlp (B may not be worse than this, e.g. -0.002), min_mean_dlp_lower (the same
for the lower bound dlp - 3 se), max_mean_kl, max_kl, max_shift, min_same_top1, max_bad_rows (default 0). Without --thresholds the
requirement is {"bytes": true}. Runs with different --step, -ub or builds may be compared: that is what the comparison is for.
"""
import json
import math
import sys

import numpy as np

KEYS = {"bytes", "max_abs_dlp", "max_abs_mean_dlp", "min_mean_dlp", "min_mean_dlp_lower", "max_mean_kl", "max_kl", "max_shift", "min_same_top1", "max_bad_rows"}
BLOCK = 256
N_BOOT = 4000


class Incomparable(Exception):
    pass


def load(path):
    with open(path, "rb") as f:
        data = f.read()
    if not data.endswith(b"\n"):
        raise Incomparable(f"{path}: the last line is torn (unfinished run)")
    lines = data.decode("utf-8").splitlines()
    if not lines:
        raise Incomparable(f"{path}: empty")
    header = json.loads(lines[0]).get("header")
    if not header:
        raise Incomparable(f"{path}: no shura-logp header")
    units = {}
    for line in lines[1:]:
        u = json.loads(line)
        if u["id"] in units:
            raise Incomparable(f"{path}: unit {u['id']} appears twice")
        n = len(u["pos"])
        if any(len(u[k]) != n for k in ("tok", "lp", "hash", "bad", "top_id", "top_lp")):
            raise Incomparable(f"{path}: unit {u['id']} is inconsistent")
        units[u["id"]] = u
    if len(units) != header["n_units"]:
        raise Incomparable(f"{path}: {len(units)} of {header['n_units']} units (unfinished run)")
    return header, units


def position(a, b, i):
    """kl20, largest shift, same top1 of position i, both rows finite"""
    top_a = dict(zip(a["top_id"][i], a["top_lp"][i]))
    top_b = dict(zip(b["top_id"][i], b["top_lp"][i]))
    pairs = {t: (top_a[t], top_b[t]) for t in top_a.keys() & top_b.keys()}
    pairs[a["tok"][i]] = (a["lp"][i], b["lp"][i])
    kl = 0.0
    shift = 0.0
    mass_a = mass_b = 0.0
    for la, lb in pairs.values():
        pa = math.exp(la)
        mass_a += pa
        mass_b += math.exp(lb)
        kl += pa * (la - lb)
        shift = max(shift, abs(la - lb))
    rest_a, rest_b = max(1.0 - mass_a, 1e-7), max(1.0 - mass_b, 1e-7)  # 1e-7: the precision of the written log probabilities
    kl += rest_a * math.log(rest_a / rest_b)
    return max(kl, 0.0), shift, a["top_id"][i][0] == b["top_id"][i][0]


def compare_unit(a, b):
    n = len(a["pos"])
    r = {"n": n, "equal": 0, "bad_a": 0, "bad_b": 0, "dlp": np.full(n, np.nan), "kl": [], "shift": 0.0, "top1": 0, "compared": 0}
    for i in range(n):
        same = a["hash"][i] == b["hash"][i]
        r["equal"] += same
        r["bad_a"] += a["bad"][i] > 0
        r["bad_b"] += b["bad"][i] > 0
        if a["lp"][i] is None or b["lp"][i] is None:
            continue
        r["dlp"][i] = b["lp"][i] - a["lp"][i]
        if same:
            kl, shift, top1 = 0.0, 0.0, True
        else:
            kl, shift, top1 = position(a, b, i)
        r["kl"].append(kl)
        r["shift"] = max(r["shift"], shift)
        r["top1"] += top1
        r["compared"] += 1
    return r


def bootstrap_se(groups):
    """standard error of sum(dlp)/count, resampling the groups (sum, count)"""
    groups = [g for g in groups if g[1] > 0]
    if len(groups) < 2:
        return None
    s = np.array([g[0] for g in groups])
    c = np.array([g[1] for g in groups], dtype=float)
    rng = np.random.default_rng(1)
    ratios = []
    for start in range(0, N_BOOT, 500):
        idx = rng.integers(0, len(groups), size=(min(500, N_BOOT - start), len(groups)))
        ratios.append(s[idx].sum(axis=1) / c[idx].sum(axis=1))
    return float(np.concatenate(ratios).std(ddof=1))


def summary(results):
    dlp = np.concatenate([r["dlp"] for r in results])
    dlp = dlp[~np.isnan(dlp)]
    kl = [k for r in results for k in r["kl"]]
    n = sum(r["n"] for r in results)
    compared = sum(r["compared"] for r in results)
    if len(results) >= 10:
        groups, unit = [(np.nansum(r["dlp"]), r["compared"]) for r in results], "units"
    else:
        groups, unit = [], f"blocks of {BLOCK}"
        for r in results:
            for p in range(0, r["n"], BLOCK):
                part = r["dlp"][p:p + BLOCK]
                groups.append((np.nansum(part), int((~np.isnan(part)).sum())))
    se = bootstrap_se(groups)
    mean = float(dlp.mean()) if compared else None
    return {
        "units": len(results), "positions": n, "compared": compared, "equal": sum(r["equal"] for r in results),
        "mean_dlp": mean, "se": se, "se_over": unit, "z": mean / se if compared and se else None,
        "mean_dlp_lower": mean - 3.0 * se if compared and se is not None else None,
        "max_abs_dlp": float(np.abs(dlp).max()) if compared else None,
        "mean_kl": float(np.mean(kl)) if kl else None, "max_kl": float(np.max(kl)) if kl else None,
        "max_shift": max(r["shift"] for r in results) if compared else None,
        "same_top1": sum(r["top1"] for r in results) / compared if compared else None,
        "bad_a": sum(r["bad_a"] for r in results), "bad_b": sum(r["bad_b"] for r in results),
    }


def violations(s, th):
    out = []
    if th.get("bytes") and s["equal"] != s["positions"]:
        out.append(f"bytes: {s['positions'] - s['equal']} of {s['positions']} rows differ")
    bad = max(s["bad_a"], s["bad_b"])
    if bad > th.get("max_bad_rows", 0):
        out.append(f"NaN/Inf rows: A {s['bad_a']}, B {s['bad_b']}")
    checks = (("max_abs_dlp", s["max_abs_dlp"], lambda v, t: v > t), ("max_abs_mean_dlp", s["mean_dlp"], lambda v, t: abs(v) > t),
              ("min_mean_dlp", s["mean_dlp"], lambda v, t: v < t), ("min_mean_dlp_lower", s["mean_dlp_lower"], lambda v, t: v < t),
              ("max_mean_kl", s["mean_kl"], lambda v, t: v > t),
              ("max_kl", s["max_kl"], lambda v, t: v > t), ("max_shift", s["max_shift"], lambda v, t: v > t),
              ("min_same_top1", s["same_top1"], lambda v, t: v < t))
    for key, value, fails in checks:
        if key not in th:
            continue
        if value is None:
            out.append(f"{key}: nothing to compare")
        elif fails(value, th[key]):
            out.append(f"{key}: {value:.6g} (threshold {th[key]:g})")
    return out


def thresholds(path):
    if path is None:
        return {"default": {"bytes": True}, "slices": {}}
    with open(path, encoding="utf-8") as f:
        t = json.load(f)
    if not isinstance(t, dict) or set(t) - {"default", "slices", "comment"} or "default" not in t:
        raise Incomparable(f"{path}: expected {{\"default\": {{...}}, \"slices\": {{...}}}}")
    for name, entry in [("default", t["default"])] + list(t.get("slices", {}).items()):
        if set(entry) - KEYS or not entry and name == "default":
            raise Incomparable(f"{path}: unknown or missing keys in {name}: {sorted(set(entry) - KEYS)}")
    t.setdefault("slices", {})
    return t


def fmt(v, spec=".3g"):
    return "-" if v is None else format(v, spec)


def compare(path_a, path_b, th):
    ha, a = load(path_a)
    hb, b = load(path_b)
    for key in ("n_vocab", "n_top"):
        if ha[key] != hb[key]:
            raise Incomparable(f"\"{key}\" differs: {ha[key]} and {hb[key]}")
    if a.keys() != b.keys():
        diff = sorted(a.keys() ^ b.keys())
        raise Incomparable(f"different units: {len(diff)} ids only on one side, e.g. {diff[:5]}")
    for uid in a:
        for key in ("slice", "tokens_hash", "n_input", "pos", "tok"):
            if a[uid][key] != b[uid][key]:
                raise Incomparable(f"unit {uid}: \"{key}\" differs (other tokens or another window)")
    per_unit = {uid: compare_unit(a[uid], b[uid]) for uid in a}
    slices = {}
    for uid in a:
        slices.setdefault(a[uid]["slice"], []).append(per_unit[uid])
    unknown = set(th["slices"]) - set(slices)
    if unknown:
        raise Incomparable(f"thresholds name slices that are not in the files: {sorted(unknown)}")
    run = ("commit", "n_ubatch", "n_batch", "step", "reset")
    report = {"a": path_a, "b": path_b, "run_a": {k: ha.get(k) for k in run}, "run_b": {k: hb.get(k) for k in run},
              "slices": {}, "violations": [], "units": {}}
    for name in sorted(slices):
        s = summary(slices[name])
        rule = dict(th["default"], **th["slices"].get(name, {}))
        report["slices"][name] = dict(s, thresholds=rule)
        report["violations"] += [f"{name}: {v}" for v in violations(s, rule)]
    report["all"] = summary(list(per_unit.values()))
    report["units"] = {uid: dict(summary([per_unit[uid]]), slice=a[uid]["slice"]) for uid in a}
    return report


def table(report, with_units):
    for side in ("a", "b"):
        print(side.upper() + ": " + report[side] + "  " + " ".join(f"{k}={v}" for k, v in report["run_" + side].items()))
    head = f"{'slice':<24}{'units':>6}{'pos':>9}{'equal':>9}{'dlp':>11}{'se':>10}{'z':>8}{'|dlp|max':>10}{'kl20':>10}{'kl20max':>10}{'shift':>9}{'top1':>8}{'bad A/B':>10}"
    print(head)
    rows = list(report["slices"].items()) + [("all", report["all"])]
    if with_units:
        rows += [(f"  {uid}", s) for uid, s in report["units"].items()]
    for name, s in rows:
        print(f"{name[:23]:<24}{s['units']:>6}{s['positions']:>9}{s['equal']:>9}{fmt(s['mean_dlp'], '+.2e'):>11}{fmt(s['se'], '.1e'):>10}{fmt(s['z'], '+.1f'):>8}"
              f"{fmt(s['max_abs_dlp']):>10}{fmt(s['mean_kl']):>10}{fmt(s['max_kl']):>10}{fmt(s['max_shift']):>9}"
              f"{fmt(s['same_top1'], '.4f'):>8}{str(s['bad_a']) + '/' + str(s['bad_b']):>10}")


def main(argv):
    args = list(argv)
    opt = {"--thresholds": None, "--json": None}
    for key in opt:
        if key in args:
            i = args.index(key)
            if i + 1 >= len(args):
                raise Incomparable(f"{key} needs a value")
            opt[key] = args[i + 1]
            del args[i:i + 2]
    with_units = "--units" in args
    if with_units:
        args.remove("--units")
    if len(args) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    report = compare(args[0], args[1], thresholds(opt["--thresholds"]))
    table(report, with_units)
    report["result"] = "outside" if report["violations"] else "within"
    for v in report["violations"]:
        print("outside the thresholds:", v)
    print("result:", report["result"], "the thresholds")
    if opt["--json"]:
        with open(opt["--json"], "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1, ensure_ascii=False)
    return 1 if report["violations"] else 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (Incomparable, OSError, ValueError, KeyError, TypeError) as e:
        print("cannot compare:", e, file=sys.stderr)
        sys.exit(2)
