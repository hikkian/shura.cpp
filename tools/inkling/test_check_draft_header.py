#!/usr/bin/env python3
"""INK13 step 4: tests of check_draft_header.py on tiny synthetic GGUF files (no model needed) and, when it is on disk, on the real Unsloth drafter."""
import os, sys, tempfile, unittest
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "gguf-py"))
import check_draft_header as C
from gguf import GGUFWriter

E, FF, NH, NKV, HK, RANK, V, VU, NL = 16, 32, 4, 2, 8, 4, 64, 60, 2
def make(path, drop=(), shapes=None, conf=False):
    w = GGUFWriter(str(path), "dflash"); u = w.add_uint32
    for k, v in (("block_count", NL), ("embedding_length", E), ("feed_forward_length", FF), ("attention.head_count", NH), ("attention.head_count_kv", NKV),
                 ("attention.key_length", HK), ("block_size", 8), ("vocab_size", V), ("vocab_size_unpadded", VU), ("dspark.markov_rank", RANK)): u("dflash." + k, v)
    w.add_array("dflash.target_layers", [5, 23, 41, 48]); w.add_bool("dflash.has_confidence_head", conf)
    shapes = shapes or {}
    t = {"markov_w1.weight": (RANK, V), "markov_w2.weight": (RANK, V), "fc.weight": (E * 4, E), "enc.output_norm.weight": (E,), "output_norm.weight": (E,)}
    for i in range(NL):
        for n, s in (("attn_norm", (E,)), ("attn_q", (E, HK * NH)), ("attn_k", (E, HK * NKV)), ("attn_output", (HK * NH, E)), ("attn_q_norm", (HK,)), ("attn_k_norm", (HK,)),
                     ("ffn_norm", (E,)), ("ffn_gate", (E, FF)), ("ffn_down", (FF, E)), ("ffn_up", (E, FF))): t[f"blk.{i}.{n}.weight"] = s
    if conf: t["conf_proj.weight"] = (E + RANK, 1); t["conf_proj.bias"] = (1,)
    for n, s in t.items():
        if n in drop: continue
        s = shapes.get(n, s); w.add_tensor(n, np.zeros(tuple(reversed(s)), dtype=np.float32))     # gguf-py takes numpy shape = reversed ggml ne
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

class Draft(unittest.TestCase):
    def setUp(self): self.tmp = tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None); self.addCleanup(self.tmp.cleanup); self.p = Path(self.tmp.name) / "d.gguf"
    def test_a_file_of_the_loaders_format_passes(self):
        make(self.p); bad, warn, s = C.check(str(self.p)); self.assertEqual(bad, []); self.assertEqual(s["rank"], RANK); self.assertEqual(s["vocab_unpadded"], VU)
    def test_missing_markov_w2_is_named(self):
        make(self.p, drop=("markov_w2.weight",)); bad, _, _ = C.check(str(self.p)); self.assertEqual(bad, ["no markov_w2.weight"])
    def test_wrong_shapes_are_named(self):
        make(self.p, shapes={"markov_w2.weight": (RANK, V - 1), "blk.1.attn_k.weight": (E, 3)}); bad, _, _ = C.check(str(self.p))
        self.assertTrue(any(b.startswith("markov_w2.weight has shape") for b in bad)); self.assertTrue(any(b.startswith("blk.1.attn_k.weight has shape") for b in bad))
    def test_confidence_head_missing_is_a_warning_the_loader_accepts_it(self):
        make(self.p, conf=False); self.assertEqual(C.check(str(self.p))[0], [])
        make(self.p, conf=True, drop=("conf_proj.weight",)); bad, warn, _ = C.check(str(self.p)); self.assertEqual(bad, []); self.assertTrue(any("has_confidence_head" in w for w in warn))
    def test_optional_head_parts_do_not_fail(self):
        make(self.p); self.assertEqual(C.check(str(self.p))[0], [])           # no markov_w2.scale, no joint_proj, no mask_embd: all optional
    def test_the_unsloth_file_on_disk_is_refused_with_markov_w2(self):
        f = Path.home() / "Desktop/AI/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf"
        if not f.exists(): self.skipTest("the drafter is not on this machine")
        bad, _, s = C.check(str(f)); self.assertIn("no markov_w2.weight", bad); self.assertEqual(s["rank"], 256); self.assertEqual(s["vocab_unpadded"], 200058)
if __name__ == "__main__": unittest.main()
