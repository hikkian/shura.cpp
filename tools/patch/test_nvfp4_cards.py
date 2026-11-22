#!/usr/bin/env python3
"""INK13 step 5: cards over NVFP4 experts with their `.scale`: make_card.py puts the paired whole `.scale` slice into the card; a Python mirror of the loader's checks
(src/llama-patch.cpp:300-365, content hash) accepts it; apply -> remove returns the base bytes. Synthetic model always; the real Inkling file when it is on disk.
  python3 test_nvfp4_cards.py [-v]"""
import hashlib, json, mmap, os, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "gguf-py"))
import make_card as mc
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as Q
REAL = Path.home() / "Desktop/AI/models/inkling2/Inkling-2-Mini-UD-Q3_K_XL.gguf"
NE0, NE1, NEXP = 128, 6, 8                      # NVFP4: 64 values in 36 bytes per block

def make_model(path, seed):
    rng = np.random.default_rng(seed); w = GGUFWriter(str(path), "llama")
    w.add_uint32("llama.block_count", 2)
    for L in range(2):
        nb = NE0 // 64 * 36                       # bytes of one row
        w.add_tensor(f"blk.{L}.ffn_gate_up_exps.weight", rng.integers(0, 255, (NEXP, NE1, nb), dtype=np.uint8), raw_dtype=Q.NVFP4)
        w.add_tensor(f"blk.{L}.ffn_gate_up_exps.scale", rng.random(NEXP, dtype=np.float32) + 0.5)
        w.add_tensor(f"blk.{L}.ffn_down_exps.weight", rng.integers(0, 255, (NEXP, NE1, nb), dtype=np.uint8), raw_dtype=Q.NVFP4)   # no companion scale
        w.add_tensor(f"blk.{L}.attn_norm.weight", rng.random(16, dtype=np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def card_slices(card_path):
    r = GGUFReader(card_path); F = lambda k: r.fields[k]
    s = lambda k: [bytes(F(k).parts[i]).decode() for i in F(k).data]
    tg, bs = s("shura.patch.targets"), s("shura.patch.base_sha256"); ex = [int(F("shura.patch.experts").parts[i][0]) for i in F("shura.patch.experts").data]
    content = bytes(F("shura.patch.content_sha256").parts[F("shura.patch.content_sha256").data[0]]).decode()
    layout = bytes(F("shura.patch.base_layout_sha256").parts[F("shura.patch.base_layout_sha256").data[0]]).decode()
    ts = {t.name: t for t in r.tensors}
    return [{"target": tg[i], "expert": ex[i], "base_sha": bs[i], "type": ts[f"slice.{i}"].tensor_type, "shape": [int(x) for x in ts[f"slice.{i}"].shape],
             "data": bytes(ts[f"slice.{i}"].data.tobytes())} for i in range(len(tg))], content, layout

def mirror_loader(card_path, base_path):
    """The checks of llama_patch_load (src/llama-patch.cpp:300-365) and of the apply: returns (applied bytes by tensor, base bytes by tensor)."""
    slices, content, layout = card_slices(card_path); rb = GGUFReader(base_path); tb = {t.name: t for t in rb.tensors}
    assert layout == mc.layout_sha256(rb), "layout hash"
    h = hashlib.sha256()
    for s in slices: h.update(f"{s['target']}\t{s['expert']}\t{hashlib.sha256(s['data']).hexdigest()}\n".encode())
    assert h.hexdigest() == content, "content hash"
    seen = {}
    base_bytes = {n: bytes(t.data.tobytes()) for n, t in ((s["target"], tb[s["target"]]) for s in slices)}
    applied = {n: bytearray(b) for n, b in base_bytes.items()}
    for s in slices:
        t = tb[s["target"]]; assert s["type"] == t.tensor_type, f"type of {s['target']}"
        tshape = [int(x) for x in t.shape]
        if s["expert"] >= 0:
            assert s["target"].endswith("_exps.weight") and len(tshape) == 3, "an expert slice of a tensor that is not a stacked expert tensor"
            assert s["expert"] < tshape[-1], "expert out of range"
            per = len(base_bytes[s["target"]]) // tshape[-1]; off = s["expert"] * per
            assert len(s["data"]) == per, "size of an expert slice"
        else:
            assert s["shape"] == tshape, f"shape of whole tensor {s['target']}"
            per, off = len(base_bytes[s["target"]]), 0
        assert (s["target"], s["expert"]) not in seen and (s["target"], -1) not in seen, "overlap"
        seen[(s["target"], s["expert"])] = 1
        assert hashlib.sha256(base_bytes[s["target"]][off:off + per]).hexdigest() == s["base_sha"], "base hash of the replaced bytes"
        applied[s["target"]][off:off + per] = s["data"]
    return {n: bytes(b) for n, b in applied.items()}, base_bytes, slices

def run(*args):
    p = subprocess.run([sys.executable, str(HERE / "make_card.py"), *args], capture_output=True, text=True); assert p.returncode == 0, p.stderr + p.stdout; return json.loads(p.stdout.strip().splitlines()[-1])

class Cards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None); d = Path(cls.tmp.name)
        cls.base, cls.donor = d / "base.gguf", d / "donor.gguf"; make_model(cls.base, 1); make_model(cls.donor, 2); cls.d = d
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def test_identity_card_has_the_paired_scale_and_changes_nothing(self):
        out = self.d / "id.gguf"; r = run("--base", str(self.base), "--out", str(out), "--name", "id", "--identity", "5")
        applied, base, slices = mirror_loader(str(out), str(self.base))
        scales = [s for s in slices if s["target"].endswith(".scale")]
        weights = [s for s in slices if s["target"].endswith("_exps.weight")]
        self.assertTrue(weights); self.assertTrue(all(s["expert"] == -1 for s in scales))
        self.assertTrue(all(s["target"].replace("weight", "scale") in {x["target"] for x in scales} for s in weights if "gate_up" in s["target"]))
        self.assertTrue(all("ffn_down" not in s["target"] for s in scales), "no scale slice for a tensor without a scale")
        self.assertEqual(applied, base); self.assertEqual(r["changed"], 0)
    def test_donor_card_moves_the_scale_entry_with_the_expert(self):
        pairs = self.d / "pairs.json"; pairs.write_text(json.dumps({"pairs": [[0, 3], [1, 5]]})); out = self.d / "donor.card.gguf"
        run("--base", str(self.base), "--out", str(out), "--name", "donor", "--donor", str(self.donor), "--pairs", str(pairs), "--kinds", "gate_up")
        applied, base, slices = mirror_loader(str(out), str(self.base)); rd = {t.name: t for t in GGUFReader(str(self.donor)).tensors}
        for L, e in ((0, 3), (1, 5)):
            n = f"blk.{L}.ffn_gate_up_exps.scale"; got = np.frombuffer(applied[n], dtype=np.float32); was = np.frombuffer(base[n], dtype=np.float32); dn = np.asarray(rd[n].data)
            self.assertEqual(got[e], dn[e]); self.assertTrue(np.array_equal(np.delete(got, e), np.delete(was, e)), "the other experts keep their scale")
            w = f"blk.{L}.ffn_gate_up_exps.weight"; per = len(base[w]) // NEXP
            self.assertEqual(applied[w][e * per:(e + 1) * per], bytes(rd[w].data.reshape(NEXP, -1)[e].tobytes()))
            self.assertEqual(applied[w][:e * per] + applied[w][(e + 1) * per:], base[w][:e * per] + base[w][(e + 1) * per:])
    def test_apply_then_remove_gives_the_base_bytes(self):
        pairs = self.d / "p2.json"; pairs.write_text(json.dumps({"pairs": [[0, 1]]})); out = self.d / "d2.gguf"
        run("--base", str(self.base), "--out", str(out), "--name", "d2", "--donor", str(self.donor), "--pairs", str(pairs), "--kinds", "gate_up")
        applied, base, slices = mirror_loader(str(out), str(self.base))
        self.assertNotEqual(applied, base)
        restored = {n: bytearray(b) for n, b in applied.items()}                # removal: the base bytes of every slice come back (their hash is in the card)
        rb = {t.name: t for t in GGUFReader(str(self.base)).tensors}
        for s in slices:
            full = bytes(rb[s["target"]].data.tobytes()); per = len(full) // (NEXP if s["expert"] >= 0 else 1); off = max(s["expert"], 0) * per
            restored[s["target"]][off:off + per] = full[off:off + per]; self.assertEqual(hashlib.sha256(full[off:off + per]).hexdigest(), s["base_sha"])
        self.assertEqual({n: bytes(b) for n, b in restored.items()}, base)
    @unittest.skipUnless(REAL.exists(), "the real Inkling file is not on this machine")
    def test_real_inkling_file_nvfp4_experts_with_scale(self):
        out = self.d / "real.gguf"; run("--base", str(REAL), "--out", str(out), "--name", "real-id", "--identity", "24", "--identity-seed", "7")
        slices, content, layout = card_slices(str(out)); rb = GGUFReader(str(REAL)); tb = {t.name: t for t in rb.tensors}
        self.assertEqual(layout, mc.layout_sha256(rb))
        h = hashlib.sha256()
        for s in slices:
            h.update(f"{s['target']}\t{s['expert']}\t{hashlib.sha256(s['data']).hexdigest()}\n".encode())
            t = tb[s["target"]]; self.assertEqual(s["type"], t.tensor_type)
            raw = np.asarray(t.data).reshape(-1).view(np.uint8) if s["expert"] < 0 else np.asarray(t.data).reshape(int(t.shape[-1]), -1).view(np.uint8)[s["expert"]]
            self.assertEqual(hashlib.sha256(bytes(raw)).hexdigest(), s["base_sha"]); self.assertEqual(bytes(raw), s["data"], "identity: the slice is the base bytes")
        self.assertEqual(h.hexdigest(), content)
        nv = [s for s in slices if s["type"] == Q.NVFP4]; sc = [s for s in slices if s["target"].endswith(".scale")]
        self.assertTrue(nv, "no NVFP4 slice in the sample")
        w = [s for s in slices if s["target"].endswith("_exps.weight")]
        self.assertEqual({s["target"].replace("weight", "scale") for s in w if s["target"].replace("weight", "scale") in tb}, {s["target"] for s in sc})   # a scale slice for every expert tensor that has a scale
        self.assertTrue(all(s["type"] == Q.F32 and s["shape"] == [128] and s["expert"] == -1 for s in sc))
if __name__ == "__main__": unittest.main()
