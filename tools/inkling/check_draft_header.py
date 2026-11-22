#!/usr/bin/env python3
"""INK13: reads ONLY the header of a DSpark draft GGUF and checks it against what the loader of this tree needs (src/models/dflash.cpp, dspark.cpp, llama-arch.cpp).
Needs numpy and gguf-py (the tree's own: PYTHONPATH=<tree>/gguf-py). Exit 0 = the loader will accept the tensors and keys, 1 = a refusal with the reasons.

  check_draft_header.py DRAFT.gguf [--main MAIN.gguf]     --main: also compares vocab and width with the main model's header

Checks (all from the loader code, line references of the ink1 tree at 0657ed12b):
  keys    dflash.block_count, embedding_length, feed_forward_length, attention.head_count / head_count_kv / key_length, block_size, target_layers,
          vocab_size (padded rows of markov_w1 and of the lm head), vocab_size_unpadded, dspark.markov_rank, has_confidence_head
  tensors required: markov_w1.weight [rank, n_vocab_rows]; markov_w2.weight [rank, n_vocab_draft]; fc.weight; output_norm.weight; enc.output_norm.weight;
          per layer attn_norm, attn_q, attn_k, attn_output, attn_q_norm, attn_k_norm, ffn_norm, ffn_gate, ffn_down, ffn_up (dflash.cpp load_tensors_layers_base);
          optional: markov_w2.scale, conf_proj.weight/.bias (needed when has_confidence_head), joint_proj.weight/.bias, mask_embd.weight, d2t, token_embd, output
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
from gguf import GGUFReader

def field(r, key, default=None):
    f = r.fields.get(key)
    if f is None: return default
    if f.types[0].name == "STRING": return bytes(f.parts[f.data[0]]).decode()
    if len(f.data) == 1: v = f.parts[f.data[0]][0]; return v.item() if hasattr(v, "item") else v
    return [int(f.parts[i][0]) for i in f.data]

def check(path, main=None):
    r = GGUFReader(path); bad = []; warn = []
    arch = field(r, "general.architecture")
    if arch != "dflash": bad.append(f"general.architecture is {arch!r}, the loader needs 'dflash'")
    K = lambda k, d=None: field(r, "dflash." + k, d)
    n_layer, n_embd, n_ff = K("block_count"), K("embedding_length"), K("feed_forward_length")
    n_head, n_head_kv, hk = K("attention.head_count"), K("attention.head_count_kv"), K("attention.key_length")
    for name, v in (("block_count", n_layer), ("embedding_length", n_embd), ("feed_forward_length", n_ff), ("attention.head_count", n_head),
                    ("attention.head_count_kv", n_head_kv), ("attention.key_length", hk), ("block_size", K("block_size")), ("target_layers", K("target_layers")),
                    ("vocab_size", K("vocab_size")), ("dspark.markov_rank", K("dspark.markov_rank"))):
        if v is None: bad.append(f"key dflash.{name} is missing")
    if bad: return bad, warn, {}
    rank, vocab_rows, vocab_un = K("dspark.markov_rank"), K("vocab_size"), K("vocab_size_unpadded")
    conf = bool(K("has_confidence_head", False))
    T = {t.name: [int(x) for x in t.shape] for t in r.tensors}
    def need(name, shape, required=True):
        if name not in T:
            if required: bad.append(f"no {name}")
            return
        if shape is not None and T[name] != list(shape): bad.append(f"{name} has shape {T[name]}, the loader needs {list(shape)}")
    # the DSpark head (dspark.cpp load_tensors_dspark)
    need("markov_w1.weight", (rank, vocab_rows))
    if "markov_w1.weight" in T and T["markov_w1.weight"][0] != rank: bad.append(f"markov_w1.weight rank {T['markov_w1.weight'][0]} differs from dflash.dspark.markov_rank {rank}")
    d2t = T.get("d2t"); n_draft = d2t[0] if d2t else vocab_rows
    need("markov_w2.weight", (rank, n_draft))
    need("markov_w2.scale", (1,), False)
    need("conf_proj.weight", (n_embd + rank, 1), conf); need("conf_proj.bias", (1,), conf)
    if "joint_proj.weight" in T:
        need("joint_proj.weight", (n_embd + 2 * rank, 3 * rank)); need("joint_proj.bias", (3 * rank,))
    # the DFlash body (dflash.cpp load_arch_tensors, load_tensors_layers_base)
    n_inp = n_embd * len(K("target_layers", []))
    need("fc.weight", (n_inp, n_embd) if n_inp else None); need("enc.output_norm.weight", (n_embd,)); need("output_norm.weight", (n_embd,))
    for i in range(n_layer):
        p = f"blk.{i}."
        for nm, sh in (("attn_norm", (n_embd,)), ("attn_q", (n_embd, hk * n_head)), ("attn_k", (n_embd, hk * n_head_kv)), ("attn_output", (hk * n_head, n_embd)),
                       ("attn_q_norm", (hk,)), ("attn_k_norm", (hk,)), ("ffn_norm", (n_embd,)), ("ffn_gate", (n_embd, n_ff)), ("ffn_down", (n_ff, n_embd)), ("ffn_up", (n_embd, n_ff))):
            need(p + nm + ".weight", sh)
    if vocab_un is not None and vocab_un > vocab_rows: bad.append(f"dflash.vocab_size_unpadded {vocab_un} is larger than vocab_size {vocab_rows}")
    if main:
        m = GGUFReader(main); arch_m = field(m, "general.architecture")
        n_m = len(field(m, "tokenizer.ggml.tokens") or []) if False else None
        mt = {t.name: [int(x) for x in t.shape] for t in m.tensors}
        emb = mt.get("token_embd.weight")
        if emb and emb[0] != n_embd: bad.append(f"main model width {emb[0]} differs from the draft's embedding_length {n_embd}")
        if emb and emb[1] != vocab_rows: warn.append(f"main model embedding rows {emb[1]} differ from the draft's dflash.vocab_size {vocab_rows} (the loader reads markov_w1 with n_vocab of the MAIN model)")
    known = {"markov_w1.weight", "markov_w2.weight", "markov_w2.scale", "conf_proj.weight", "conf_proj.bias", "joint_proj.weight", "joint_proj.bias", "fc.weight",
             "enc.output_norm.weight", "output_norm.weight", "mask_embd.weight", "d2t", "token_embd.weight", "output.weight"}
    extra = sorted(n for n in T if not n.startswith("blk.") and n not in known)
    summary = {"tensors": len(T), "layers": n_layer, "rank": rank, "vocab_rows": vocab_rows, "vocab_unpadded": vocab_un, "block_size": K("block_size"),
               "has_confidence_head": conf, "not_read_by_the_loader": extra}
    return bad, warn, summary

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("draft"); ap.add_argument("--main"); a = ap.parse_args()
    bad, warn, s = check(a.draft, a.main)
    print(f"{a.draft}: {s}")
    for w in warn: print("warning:", w)
    for b in bad: print("REFUSED:", b)
    print("OK: the loader will accept this file" if not bad else f"REFUSED: {len(bad)} problem(s)")
    return 1 if bad else 0
if __name__ == "__main__": sys.exit(main())
