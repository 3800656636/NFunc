import numpy as np
import unittest

from nfunc.models import register
from nfunc.models._data import arrays
from nfunc.registry import Registry, ResolveError
from nfunc.spec import SpecError


class ModelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = Registry()
        cls.lib.install(register)
        cls.f = arrays("fixtures.npz")

    def test_neural_source_equivalence(self):
        pairs = self.f["pairs"]
        for name in ("A", "B"):
            result = self.lib.call("hinge.will_tip", {"body": pairs[:, :6], "force": pairs[:, 6]},
                                   provider=name)
            np.testing.assert_array_equal(result["tip"], self.f["native_" + name])
            self.assertEqual(int(np.sum(result["tip"] == self.f["truth"])), 767)

    def test_python_neural_replay(self):
        for name in ("A", "B"):
            result = self.lib.call("hinge.critical_force", {"body": self.f["body"]}, provider=name)
            self.assertTrue(result["valid"].all())
            np.testing.assert_allclose(result["force"], self.f["force_" + name], rtol=0, atol=1e-6)
        plan = self.lib.call("hinge.plan", {"body": self.f["body"], "wire": self.f["wire"]})
        np.testing.assert_array_equal(plan["valid"], np.isfinite(self.f["plan"]))
        np.testing.assert_allclose(plan["force"], np.nan_to_num(self.f["plan"]), rtol=0, atol=1e-6)
        self.assertEqual(plan["valid"].sum(), 377)
        self.assertTrue(np.all(plan["force"][~plan["valid"]] == 0.))

    def test_input_errors(self):
        with self.assertRaises(ResolveError):
            self.lib.resolve("hinge.will_tip")
        for bad in (.04, .41):
            with self.assertRaises(SpecError):
                self.lib.call("hinge.plan", {"body": self.f["body"][:1], "wire": [bad]})
        with self.assertRaises(SpecError):
            self.lib.call("hinge.plan", {"body": self.f["body"][:2], "wire": [.2]})
        with self.assertRaises(SpecError):
            self.lib.call("hinge.plan", {"body": [[1., .3, .15, .8, 1., .208]], "wire": [.2]})
        with self.assertRaises(SpecError):
            self.lib.call("sound.classify", {"tokens": np.zeros((1, 64, 120), np.float32)})

    def test_audio_dsp_interface(self):
        pcm = np.zeros((2, 19440), np.float32)
        pcm[1] = np.sin(2 * np.pi * 440. * np.arange(19440) / 16000.)
        original = pcm.copy()
        features = self.lib.call("sound.encode", {"samples": pcm})
        np.testing.assert_array_equal(pcm, original)
        self.assertEqual(features["tokens"].shape, (2, 120, 64))
        self.assertEqual(features["tokens"].dtype, np.float32)
        self.assertTrue(np.isfinite(features["tokens"]).all())
        result = self.lib.call("sound.classify", features)
        np.testing.assert_array_equal(result["program"], result["repeat"] & result["bandlimit"])

    def test_audio_against_torch_reference(self):
        # Fixed synthetic features. The expected indices came from the original CPU
        # PyTorch program; the sample package contains no recorded voice features.
        s = arrays("sound.npz")
        rng = np.random.default_rng(2)
        tokens = rng.normal(0., 1., (32, 120, 64)).astype("f") * s["std"] + s["mean"]
        tokens[::2, 30:60] = tokens[::2, :30]
        tokens[::3, :, 48:] -= 5
        tokens[::5] += 5
        result = self.lib.call("sound.classify", {"tokens": tokens})
        np.testing.assert_array_equal(np.flatnonzero(result["repeat"]), [5, 10, 20, 25])
        np.testing.assert_array_equal(np.flatnonzero(result["bandlimit"]), [3, 6, 9, 12, 18, 21, 24, 27])
        self.assertFalse(result["program"].any())


if __name__ == "__main__":
    unittest.main()
