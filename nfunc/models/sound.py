"""Python log-filterbank conversion and the frozen Phase 2 temporal sound circuit."""
import numpy as np

from ..spec import FunctionSpec, TensorSpec
from ._data import arrays

SR, WIN, HOP, FFT, T, D = 16000, 400, 160, 512, 120, 64
LENGTH = WIN + (T - 1) * HOP
SAMPLES = TensorSpec("float32", ("B", LENGTH), semantic="sound.mono16k")
TOKENS = TensorSpec("float32", ("B", T, D), semantic="sound.tokens.v1")
FAULTS = {name: TensorSpec("bool", ("B",), semantic="sound." + name)
          for name in ("repeat", "bandlimit", "program")}


def _filterbank():
    bins = np.fft.rfftfreq(FFT, 1 / SR)
    edges = 700 * np.expm1(np.linspace(np.log1p(45 / 700), np.log1p(7700 / 700), D + 2))
    slopes = (bins[:, None] - edges[:-1]) / np.diff(edges)
    weights = np.minimum(slopes[:, :-1], 1. - slopes[:, 1:]).clip(min=0.)
    return (weights / weights.sum(0)).astype(np.float32)


def encode(samples):
    # Each 16 kHz mono input is one 19,440-sample segment. Match the training normalization.
    signal = samples.astype(np.float64)
    signal -= signal.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(signal ** 2, axis=1, keepdims=True))
    signal = (signal / np.maximum(rms, 1e-8)).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(signal, WIN, axis=-1)[:, ::HOP]
    spectrum = np.fft.rfft(frames * np.hanning(WIN).astype(np.float32), n=FFT, axis=-1)
    power = np.square(np.abs(spectrum)).astype(np.float32)
    e = (power.reshape(-1, FFT // 2 + 1) @ _filterbank()).reshape(len(samples), T, D)
    return {"tokens": np.log(e + 1e-7).astype(np.float32)}


def classify(tokens):
    s = arrays("sound.npz")

    def linear(x, key):
        return x @ s[key + "_w"].T + s[key + "_b"]

    x = ((tokens - s["mean"]) / s["std"]).clip(-10., 10.)
    h = a = np.tanh(linear(x, "stem"))
    for r in range(4):
        lag = 1 << r
        previous = np.pad(h[:, :-lag], ((0, 0), (lag, 0), (0, 0)))
        z = np.concatenate((h, previous, a), axis=-1)
        h = h[:, :, s[f"res{r}"]]
        with np.errstate(over="ignore"):
            gate = 1. / (1. + np.exp(-linear(z, f"g{r}")))
        h = h + gate * (np.tanh(linear(z, f"v{r}")) - h)
    vec = np.concatenate((h.mean(axis=1), h.std(axis=1, ddof=1), h.max(axis=1),
                          h.min(axis=1), np.abs(np.diff(h, axis=1)).max(axis=1)), axis=1)
    pred = (vec[:, s["address"]] * s["sign"] - s["cuts"]) > 0
    return {"repeat": pred[:, 0], "bandlimit": pred[:, 1], "program": pred.all(axis=1)}


def bindings():
    yield (FunctionSpec("sound.encode", {"samples": SAMPLES}, {"tokens": TOKENS}, provider="dsp",
                        description="Mono 16 kHz log filterbank. One 1.215 s segment per row."), encode)
    yield (FunctionSpec("sound.classify", {"tokens": TOKENS}, FAULTS, provider="audio",
                        description="Channel fault predicates and their conjunction. No speech transcription."),
           classify)
