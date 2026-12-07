import json
import random
import tempfile
import unittest
from pathlib import Path

import torch

from draftscope.decode import Lookup, Yuxin, generate
from draftscope.model import Qwen


class Oracle:
    def __init__(self, table):
        self.table, self.buf = table, []

    @property
    def pos(self):
        return len(self.buf)

    def rewind(self, n):
        assert 0 <= n <= self.pos
        del self.buf[n:]

    def predict(self, ids, last=False):
        out = []
        for i in ids:
            self.buf.append(i)
            out.append(
                self.table[(sum(self.buf[-3:]) + len(self.buf) % 4) % len(self.table)]
            )
        return out[-1:] if last else out


class DecodeTests(unittest.TestCase):
    def test_randomized_equivalence(self):
        rng = random.Random(71)
        for _ in range(300):
            m = Oracle([rng.randrange(5) for _ in range(17)])
            prompt = [rng.randrange(5) for _ in range(rng.randint(1, 20))]
            budget = rng.randint(1, 50)
            stop = (4,) if rng.random() < 0.5 else ()
            ref = generate(m, prompt, budget, "greedy", stops=stop)["ids"]
            for mode in ("fixed", "yuxin"):
                r = generate(m, prompt, budget, mode, rng.randint(1, 12), stop)
                self.assertEqual(ref, r["ids"])
                self.assertEqual(m.buf, prompt + ref[:-1])
                self.assertLessEqual(len(ref), budget)

    def test_lookup(self):
        self.assertEqual(Lookup().propose([1, 2, 3, 1, 2], 2), (2, [3, 1]))

    def test_expensive_drafts(self):
        p = Yuxin(4)
        p.observe(1, 0, 0, 1)
        for k in range(1, 5):
            p.observe(1, k, 0, 100)
        self.assertEqual(p.choose(1, 4), 0)

    def test_attention_rollback(self):
        torch.manual_seed(9)
        torch.set_num_threads(1)
        c = {
            "model_type": "qwen2",
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "hidden_size": 8,
            "num_hidden_layers": 2,
            "rope_theta": 10000,
        }
        w = {
            "model.embed_tokens.weight": torch.randn(17, 8),
            "model.norm.weight": torch.ones(8),
        }
        for i in range(2):
            p = f"model.layers.{i}."
            for n in ("input_layernorm", "post_attention_layernorm"):
                w[p + n + ".weight"] = torch.ones(8)
            for n, d in zip("qkvo", [8, 4, 4, 8]):
                w[p + "self_attn." + n + "_proj.weight"] = torch.randn(d, 8) / 3
            for n in ("gate", "up", "down"):
                w[p + "mlp." + n + "_proj.weight"] = torch.randn(8, 8) / 3
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(c))
            m = Qwen(root, 32, weights=w)
            ref = m.forward([1, 2, 3, 4, 5])
            m.rewind(0)
            m.forward([1, 2, 9, 9, 9, 9])
            m.rewind(2)
            torch.testing.assert_close(m.forward([3, 4, 5]), ref[2:])
            m.rewind(0)
            torch.testing.assert_close(
                torch.cat([m.forward([i]) for i in range(1, 6)]), ref
            )
            with self.assertRaises(ValueError):
                m.rewind(6)
