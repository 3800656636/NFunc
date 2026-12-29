"""Optional, offline comparison against Phase 2's original PyTorch sound circuit."""
import argparse
from hashlib import sha256
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

from nfunc.models import register
from nfunc.registry import Registry


def reference(state, tokens):
    x = ((torch.as_tensor(tokens, dtype=torch.float32) - state["mean"]) / state["std"]).clamp(-10, 10)
    h = a = F.linear(x, *state["code"]["stem"]).tanh()
    for r, (g, v, res) in enumerate(state["code"]["layers"]):
        n = 1 << r
        z = torch.cat([h, F.pad(h[:, :-n], (0, 0, n, 0)), a], -1)
        h = h[:, :, res]
        h = h + F.linear(z, *g).sigmoid() * (F.linear(z, *v).tanh() - h)
    vec = torch.cat([h.mean(1), h.std(1), h.amax(1), h.amin(1), h.diff(dim=1).abs().amax(1)], 1)
    scores = vec[:, state["address"]] * state["sign"] - state["cuts"]
    return dict(zip(state["program"] + ["program"], [*(scores > 0).numpy().T, (scores > 0).all(1).numpy()]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as z:
        raw = z.read("out/sound/export.pt")
        sample = z.read("out/sound/test.npy")
    if (sha256(raw).hexdigest() != "3babedbf8b71334cbad27c1605ef37dbff40313eac357167525fed52cf89dfff"
            or sha256(sample).hexdigest() != "56ce2ad757ec4ada88b7d83fb42e49b6c2cc27699a3a65430f774e4b0e86dd45"):
        raise ValueError("Expected the original Phase 2 sound checkpoint and held-out sample file")
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    tokens = np.load(io.BytesIO(sample), allow_pickle=False)
    registry = Registry()
    registry.install(register)
    matches = {name: 0 for name in state["program"] + ["program"]}
    with torch.inference_mode():
        for start in range(0, len(tokens), 32):
            x = tokens[start:start + 32]
            ref = reference(state, x)
            actual = registry.call("sound.classify", {"tokens": x})
            for name in matches:
                matches[name] += int((actual[name] == ref[name]).sum())
    print("Matches to PyTorch predictions, not ground truth", matches, "out of", len(tokens))
    if any(value != len(tokens) for value in matches.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
