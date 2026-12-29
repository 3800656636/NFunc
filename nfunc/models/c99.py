"""Static C99 backend for the two bundled hinge predictors and their search routine."""
from __future__ import annotations

import argparse
from importlib.resources import files
from pathlib import Path

import numpy as np

from ._data import arrays
from .hinge import G, HIGH, LOW, ROUNDS


def _literal(value, double):
    s = format(float(value), ".17g" if double else ".9g")
    if "." not in s and "e" not in s:
        s += ".0"
    return s if double else s + "f"


def _declaration(name, a):
    double = a.dtype == np.float64
    kind = "double" if double else "float"
    data = [_literal(x, double) for x in a.ravel()]
    lines = [",".join(data[i:i + 10]) for i in range(0, len(data), 10)]
    return f"static const {kind} {name}[] = {{\n" + ",\n".join(lines) + "\n};"


def _lower(prefix, values, count):
    dims = (7, 64, 64, 32, 1)
    layers, shapes = [], {"mu": (7,), "sd": (7,)}
    if count == 24:
        shapes.update(head=(30, 24), bias=(30,))
    for i, (n, m) in enumerate(zip(dims, dims[1:])):
        extra = (count,) if count > 1 else ()
        shapes[f"w{i}"] = extra + (n, m)
        shapes[f"b{i}"] = extra + (1, m)
        x, y = ("x", "a", "b", "a")[i], ("a", "b", "a", "b")[i]
        layers.append(
            f"    nf_dense({x},{n},{prefix}_w{i}+j*{n*m},{prefix}_b{i}+j*{m},{m},{y});"
        )
    declarations = []
    for key, shape in shapes.items():
        a = values[key]
        if a.shape != shape or a.dtype not in (np.float32, np.float64) or not np.isfinite(a).all():
            raise ValueError(f"Unexpected {key} array for the hinge C backend")
        declarations.append(_declaration(f"{prefix}_{key}", a))
    branch = (f"static float {prefix}_branch(const float *x,int j) {{\n"
              "    float a[64],b[64];\n" + "\n".join(layers) + "\n    return b[0];\n}")
    return "\n".join(declarations), branch


def emit(out, reach="A", tip="B"):
    """Write one self-contained header for a supported pair of frozen providers."""
    if reach not in ("A", "B") or tip not in ("A", "B"):
        raise ValueError("This backend supports only the bundled A/B checkpoints")
    wt = arrays(f"tip_{tip}.npz")
    wr = arrays(f"reach_{reach}.npz")
    t_weights, t_branch = _lower("nft", wt, 1)
    r_weights, r_branch = _lower("nfr", wr, 24)
    params = {
        "G": G, "LOW": LOW, "HIGH": HIGH, "ROUNDS": ROUNDS,
        "CUT": "(" + _literal(wt["threshold"].item(), True) + ")",
        "SIGN": int(wt["sign"].item()),
        "TABLES": t_weights + "\n" + r_weights,
        "BRANCHES": t_branch + "\n" + r_branch,
    }
    runtime = files(__package__).joinpath("data").joinpath("runtime.h.in")
    header = runtime.read_text(encoding="ascii")
    for key, value in params.items():
        header = header.replace("@" + key + "@", str(value))
    if "@" in header:
        raise ValueError("Unresolved C template placeholder")
    label = f"/* NFunc hinge example. Reach provider {reach}, tip provider {tip}. */\n"
    path = Path(out)
    path.write_text(label + header, encoding="ascii", newline="\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reach", choices=("A", "B"), default="A")
    parser.add_argument("--tip", choices=("A", "B"), default="B")
    parser.add_argument("--out", type=Path, default=Path("nfunc.h"))
    args = parser.parse_args()
    print(emit(args.out, args.reach, args.tip))


if __name__ == "__main__":
    main()
