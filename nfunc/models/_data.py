"""Package-local numeric arrays. No executable checkpoints or remote lookups."""
from functools import lru_cache
import hashlib
from importlib.resources import files
import io
import json
from types import MappingProxyType

import numpy as np


@lru_cache(maxsize=6)
def arrays(name):
    package = files(__package__).joinpath("data")
    manifest = json.loads(package.joinpath("manifest.json").read_bytes())
    if manifest.get("format") != "nfunc.example-weights/1" or name not in manifest["files"]:
        raise ValueError("Unknown sample artifact")
    raw = package.joinpath(name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["files"][name]["sha256"]:
        raise ValueError(f"Changed package data: {name}")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        values = dict(data)
    for item in values.values():
        item.setflags(write=False)
    return MappingProxyType(values)
