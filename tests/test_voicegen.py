import os
import tempfile
import unittest

import numpy as np
import torch

from src import VoiceGen as vg


class VoiceGenTest(unittest.TestCase):
    def test_estimate_f0(self):
        sr = vg.SAMPLE_RATE
        t = np.arange(sr, dtype=np.float32) / sr
        for hz in (110.0, 230.0):
            audio = 0.5 * np.sin(2 * np.pi * hz * t)
            got = vg.estimate_f0(audio, sr)
            self.assertAlmostEqual(got, hz, delta=hz * 0.08)

    def test_word_error_rate(self):
        ref = "Привет, это тест!"
        self.assertEqual(vg.word_error_rate(ref, "привет это тест"), 0.0)
        self.assertEqual(vg.word_error_rate("а б в г", "а б в д"), 0.25)
        self.assertEqual(vg.word_error_rate("а б", "в г"), 1.0)

    def test_make_embedding_shapes_and_anchor_rest(self):
        rng = np.random.default_rng(1)
        anchor = torch.stack([torch.arange(128, dtype=torch.float32), torch.ones(128)])
        rest = torch.zeros(128)
        emb, info = vg.make_embedding([("anchor", anchor)], rest, rng, strategy="anchor")
        self.assertEqual(tuple(emb.shape), (2, 128))
        self.assertIn("anchor", info)
        self.assertTrue(torch.equal(emb[1], anchor[1]))
        rand, info = vg.make_embedding([("anchor", anchor)], rest, rng, strategy="random")
        self.assertEqual(tuple(rand.shape), (2, 128))
        self.assertTrue(torch.equal(rand[1], rest))
        self.assertEqual(info, "random")

    def test_missing_custom_targets(self):
        old = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                os.makedirs("voices")
                with open("voices/config.yml", "w", encoding="utf-8") as f:
                    f.write(
                        "voices:\n"
                        "  viktor: {sex: Male, engine: silero, source: custom}\n"
                        "  anna: {sex: Female, engine: silero, source: custom}\n"
                        "  irina: {sex: Female, engine: piper, source: custom}\n"
                        "  oleg: {sex: Male, engine: silero, source: builtin}\n"
                    )
                with open("voices/anna.pt", "wb") as f:
                    f.write(b"x")
                targets = vg.missing_custom_targets()
                self.assertEqual([t["id"] for t in targets], ["viktor"])
            finally:
                os.chdir(old)


if __name__ == "__main__":
    unittest.main()
