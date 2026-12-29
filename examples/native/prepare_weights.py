"""Repackage reviewed local study artifacts. Requires torch only at conversion time."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch


def sha(data):
    return hashlib.sha256(data).hexdigest()


def convert(legacy, archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {"format": "nfunc.example-weights/1", "files": {}}

    def record(name, data, original):
        (destination / name).write_bytes(data)
        manifest["files"][name] = {"sha256": sha(data), "source_sha256": original}

    catalog = json.loads((legacy / "catalog.json").read_bytes())
    allowed = {"tip_A.npz", "tip_B.npz", "reach_A.npz", "reach_B.npz"}
    for entry in catalog["functions"]:
        name = entry["file"]
        if name not in allowed:
            raise ValueError("Unexpected artifact")
        data = (legacy / name).read_bytes()
        if sha(data) != entry["sha256"]:
            raise ValueError("Unexpected checkpoint content")
        allowed.remove(name)
        record(name, data, entry["source_sha256"])
    if allowed:
        raise ValueError("Missing hinge weight file")
    fixtures = (legacy / "fixtures.npz").read_bytes()
    record("fixtures.npz", fixtures, sha(fixtures))

    with ZipFile(archive) as z:
        raw = z.read("out/sound/export.pt")
    if sha(raw) != "3babedbf8b71334cbad27c1605ef37dbff40313eac357167525fed52cf89dfff":
        raise ValueError("Unreviewed sound export")
    s = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if s["program"] != ["repeat", "bandlimit"] or len(s["code"]["layers"]) != 4:
        raise ValueError("Unexpected classifier")
    tensors = {k: s[k] for k in ("mean", "std", "address", "cuts", "sign")}
    tensors["stem_w"], tensors["stem_b"] = s["code"]["stem"]
    for i, (g, v, res) in enumerate(s["code"]["layers"]):
        tensors[f"g{i}_w"], tensors[f"g{i}_b"] = g
        tensors[f"v{i}_w"], tensors[f"v{i}_b"] = v
        tensors[f"res{i}"] = res
    buf = io.BytesIO()
    np.savez_compressed(buf, **{k: t.detach().numpy() for k, t in tensors.items()})
    record("sound.npz", buf.getvalue(), sha(raw))
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy", type=Path, help="Local NFunc v0 bundle directory")
    parser.add_argument("archive", type=Path, help="Trusted local phase2-results.zip")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.legacy, args.archive, args.destination)
