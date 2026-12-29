"""Optional, offline example providers registered through the public NFunc API."""
from itertools import chain

from . import hinge, sound


def register(registry):
    """Install all example providers atomically. No model is run at import time."""
    registry.register_many(chain(hinge.bindings(), sound.bindings()))
