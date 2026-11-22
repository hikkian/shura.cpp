#!/usr/bin/env python3
"""SHURA (PATCH1): build an expansion card (a patch) for shura.cpp — a GGUF file with slices of the base model's tensors in the base's
own format, its manifest and the hashes the engine checks before writing anything (src/llama-patch.cpp).

  make_card.py --base BASE.gguf --out CARD.gguf --name NAME [--donor DONOR.gguf --pairs pairs.json [--kinds gate,up,down]]
               [--identity N] [--whole TENSOR[,TENSOR...]] [--recipe TEXT] [--switch always|JSON] [--privacy local]
               [--previous HASH] [--full-base-hash]

Slices:
  --donor + --pairs   experts copied byte for byte from a donor of the same type and shape (pairs.json: {"pairs": [[layer, expert], ...]}),
                      e.g. RUMIX0's recipe hy_qwen_5 (Qwen3.6 APEX experts over Tiel);
  --identity N        N expert slices with the base's own bytes (a card that changes nothing: the identity check);
  --whole T           a whole base tensor with the base's own bytes (tests).
  .scale              a stacked expert tensor with a companion `blk.L.ffn_<k>_exps.scale` (Inkling's NVFP4 experts carry one F32 scale per expert) gets the companion
                      as ONE whole-tensor slice (expert -1: the loader does not take a single entry of a 1-d tensor) in the same card: the base bytes with the entries
                      of the changed experts replaced by the donor's (identity: unchanged). Without that the new expert would be read with the old expert's scale.
                      Limits of the loader (src/llama-patch.cpp, not changed by INK13): a whole-tensor slice of `..._exps.scale` marks ALL experts of that layer as replaced in the
                      exposure accounting, and two cards of one set that touch experts of the same tensor both carry the whole scale: the loader refuses the overlap
                      (the cards of such a set must be built as one card). `--no-scales` turns the pairing off.
The base file is only read. Card format (all little endian, GGUF v3):
  shura.patch.version          u32  1
  shura.patch.manifest         str  JSON (data only): name, content_sha256, base {file, file_sha256, layout_sha256}, recipe, switch,
                                    slice budget, tests, impact, previous version, privacy class
  shura.patch.base_layout_sha256 str sha256 over "name\\ttype\\tnbytes\\n" of every base tensor in file order
  shura.patch.content_sha256   str  content_sha256 below (the loader compares it with the slices it reads)
  shura.patch.targets          [str]  base tensor of slice i
  shura.patch.experts          [i32]  expert index of slice i (-1: the whole tensor)
  shura.patch.base_sha256      [str]  sha256 of the base bytes slice i replaces
  tensors slice.0 .. slice.N-1        the bytes, same type as the target, shape one expert (ne0, ne1, 1) or the whole tensor
content_sha256 = sha256 over "target\\texpert\\tsha256(slice bytes)\\n" for every slice in order.
"""
import argparse, hashlib, json, mmap, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gguf-py"))
import numpy as np  # noqa: E402
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType  # noqa: E402

MAX_SLICES = 1 << 20


def layout_sha256(r):
    h = hashlib.sha256()
    for t in r.tensors:
        h.update(f"{t.name}\t{int(t.tensor_type)}\t{int(t.n_bytes)}\n".encode())
    return h.hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(64 << 20)
            if not b:
                return h.hexdigest()
            h.update(b)


def content_sha256(slices):
    h = hashlib.sha256()
    for n, e, data, ty, ne, base_h in slices:
        h.update(f"{n}\t{e}\t{hashlib.sha256(data).hexdigest()}\n".encode())
    return h.hexdigest()


def write_card(out, man, slices, layout=None, content_key=None):
    """slices: (target, expert, bytes, ggml type, ggml shape ne, sha256 of the base bytes). Tests call it with broken input."""
    tmp = out + ".tmp"
    w = GGUFWriter(tmp, arch="shura-card", use_temp_file=False)
    w.add_uint32("shura.patch.version", 1)
    w.add_string("shura.patch.manifest", json.dumps(man, ensure_ascii=False, separators=(",", ":")))
    w.add_string("shura.patch.base_layout_sha256", layout or man["base"]["layout_sha256"])
    w.add_string("shura.patch.content_sha256", content_key if content_key is not None else content_sha256(slices))
    w.add_array("shura.patch.targets", [s[0] for s in slices])
    w.add_array("shura.patch.experts", [int(s[1]) for s in slices])
    w.add_array("shura.patch.base_sha256", [s[5] for s in slices])
    for i, (n, e, data, ty, ne, _) in enumerate(slices):
        rows_n = int(np.prod(ne[1:]))
        arr = np.frombuffer(data, dtype=np.uint8).reshape(list(reversed(ne[1:])) + [len(data) // rows_n])
        w.add_tensor(f"slice.{i}", arr, raw_dtype=ty)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(tmp, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--donor")
    ap.add_argument("--pairs")
    ap.add_argument("--kinds", default="gate,up,down")
    ap.add_argument("--identity", type=int, default=0)
    ap.add_argument("--identity-seed", type=int, default=1)
    ap.add_argument("--whole", default="")
    ap.add_argument("--recipe", default="")
    ap.add_argument("--switch", default="always")
    ap.add_argument("--privacy", default="local")
    ap.add_argument("--previous", default="")
    ap.add_argument("--full-base-hash", action="store_true")
    ap.add_argument("--no-scales", action="store_true", help="do not pair the companion .scale of an expert tensor (the new expert would then be read with the old expert's scale)")
    a = ap.parse_args()

    rb = GGUFReader(a.base)
    tb = {t.name: t for t in rb.tensors}
    bm = mmap.mmap(os.open(a.base, os.O_RDONLY), 0, access=mmap.ACCESS_READ)
    plan = []   # (target, expert, bytes, type, ggml shape ne)

    def expert_slice(t, e):
        n_exp = int(t.shape[-1])
        per = int(t.n_bytes) // n_exp
        assert per * n_exp == int(t.n_bytes)
        return per, int(t.data_offset) + e * per

    if a.donor:
        rd = GGUFReader(a.donor)
        td = {t.name: t for t in rd.tensors}
        dm = mmap.mmap(os.open(a.donor, os.O_RDONLY), 0, access=mmap.ACCESS_READ)
        pairs = sorted({(int(L), int(e)) for L, e in json.load(open(a.pairs))["pairs"]})
        for L, e in pairs:
            for k in a.kinds.split(","):
                n = f"blk.{L}.ffn_{k}_exps.weight"
                b, d = tb[n], td[n]
                if list(b.shape) != list(d.shape) or b.tensor_type != d.tensor_type or b.n_bytes != d.n_bytes:
                    sys.exit(f"{n}: the donor is not byte-compatible")
                per, ob = expert_slice(b, e)
                _, od = expert_slice(d, e)
                plan.append((n, e, dm[od:od + per], b.tensor_type, [int(b.shape[0]), int(b.shape[1]), 1]))
    if a.identity:
        import random
        rnd = random.Random(a.identity_seed)
        exps = [t for t in rb.tensors if t.name.endswith("_exps.weight") and t.name.startswith("blk.") and len(t.shape) == 3]
        seen = {(n, e) for n, e, *_ in plan}
        added = 0
        while added < a.identity:
            t = rnd.choice(exps)
            e = rnd.randrange(int(t.shape[-1]))
            if (t.name, e) in seen:
                continue
            seen.add((t.name, e))
            per, ob = expert_slice(t, e)
            plan.append((t.name, e, bm[ob:ob + per], t.tensor_type, [int(t.shape[0]), int(t.shape[1]), 1]))
            added += 1
    # INK13: the companion scale of every expert-sliced tensor, as one whole-tensor slice with the changed entries
    changed = {}
    for n, e, data, ty, ne in plan:
        if e >= 0 and n.endswith("_exps.weight"):
            changed.setdefault(n[:-len("weight")] + "scale", {})[e] = (n, data)
    for sn, ents in sorted(changed.items()):
        if sn not in tb:
            continue
        st = tb[sn]
        if a.no_scales:
            continue
        if st.tensor_type != GGMLQuantizationType.F32 or len(st.shape) != 1:
            sys.exit(f"{sn}: expected a 1-d F32 scale, got {st.tensor_type.name} {list(st.shape)}")
        if int(st.shape[0]) != int(tb[sn[:-len('scale')] + 'weight'].shape[-1]):
            sys.exit(f"{sn}: {int(st.shape[0])} scales for {int(tb[sn[:-len('scale')] + 'weight'].shape[-1])} experts")
        buf = bytearray(bm[int(st.data_offset):int(st.data_offset) + int(st.n_bytes)])
        if a.donor:
            sd = td.get(sn)
            if sd is None or list(sd.shape) != list(st.shape) or sd.tensor_type != st.tensor_type:
                sys.exit(f"{sn}: the donor has no matching scale")
            for e in ents:
                buf[4 * e:4 * e + 4] = dm[int(sd.data_offset) + 4 * e:int(sd.data_offset) + 4 * e + 4]
        plan.append((sn, -1, bytes(buf), st.tensor_type, [int(x) for x in st.shape]))
        print(f"note: {sn} goes into the card as a whole-tensor slice (experts {sorted(ents)} changed). Another card of the same set that touches experts of this tensor "
              f"carries the whole scale as well and conflicts with this one (the loader refuses the overlap); src/llama-patch.cpp marks all experts of the layer as replaced for it.", file=sys.stderr)
    for n in [x for x in a.whole.split(",") if x]:
        t = tb[n]
        ob = int(t.data_offset)
        plan.append((n, -1, bm[ob:ob + int(t.n_bytes)], t.tensor_type, [int(x) for x in t.shape]))
    if not plan or len(plan) > MAX_SLICES:
        sys.exit("no slices (or too many)")

    # hashes: the replaced base bytes, the slice bytes, the content
    rows, ch = [], hashlib.sha256()
    for n, e, data, ty, ne in plan:
        t = tb[n]
        if e >= 0:
            per, ob = expert_slice(t, e)
        else:
            per, ob = int(t.n_bytes), int(t.data_offset)
        base_h = hashlib.sha256(bm[ob:ob + per]).hexdigest()
        sh = hashlib.sha256(data).hexdigest()
        ch.update(f"{n}\t{e}\t{sh}\n".encode())
        rows.append((n, e, base_h, sh))
    content = ch.hexdigest()
    n_changed = sum(1 for n, e, bh, sh in rows if bh != sh)

    man = {
        "format": "shura.card/1",
        "name": a.name,
        "content_sha256": content,
        "base": {"file": os.path.basename(a.base), "file_sha256": file_sha256(a.base) if a.full_base_hash else None,
                 "layout_sha256": layout_sha256(rb)},
        "slices": len(plan), "slices_changed": n_changed, "bytes": sum(len(p[2]) for p in plan),
        "recipe": a.recipe or ("donor " + os.path.basename(a.donor) + " pairs " + os.path.basename(a.pairs) if a.donor else "identity"),
        "data_refs": [], "tests_passed": [], "impact": {"speed": None, "ram_mib": 0, "vram_mib": 0},
        "previous_version": a.previous or None, "privacy": a.privacy,
        "switch": a.switch if a.switch == "always" else json.loads(a.switch),
        "slice_budget": None,
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    write_card(a.out, man, [(n, e, data, ty, ne, r[2]) for (n, e, data, ty, ne), r in zip(plan, rows)])
    print(json.dumps({"out": a.out, "slices": len(plan), "changed": n_changed, "mib": round(man["bytes"] / 2**20, 1),
                      "content_sha256": content, "layout": man["base"]["layout_sha256"][:12]}))


if __name__ == "__main__":
    main()
