"""Replays the two frozen v0 hinge checkpoints. Pure numerical simulation queries."""
from functools import partial

import numpy as np

from ..spec import FunctionSpec, TensorSpec, SpecError
from ._data import arrays

G = 9.81
LOW = .075
HIGH = 6.
ROUNDS = 12

BODY = TensorSpec("float64", ("B", 6), semantic="hinge.body.v1")
FORCE = TensorSpec("float64", ("B",), unit="N", semantic="hinge.force")
WIRE = TensorSpec("float64", ("B",), semantic="hinge.wire")
TIP = TensorSpec("bool", ("B",), semantic="hinge.tip")
REACH = TensorSpec("bool", ("B",), semantic="hinge.reach")
VALID = TensorSpec("bool", ("B",), semantic="hinge.valid")


def _validate(body, force=None, wire=None):
    mass, height, width, fraction, drag, duration = body.T
    ticks = np.rint(duration / .005)
    ok = ((.4 <= mass) & (mass <= 2.) & (.12 <= height) & (height <= .47)
          & (.25 * height <= width) & (width <= .85 * height)
          & (.5 <= fraction) & (fraction <= .98) & (.1 <= drag) & (drag <= 3.)
          & (10 <= ticks) & (ticks <= 45) & (abs(duration / .005 - ticks) < 1e-5))
    if not ok.all():
        raise SpecError("Body outside the simulated hinge domain")
    if force is not None and not ((force >= 0.) & (force <= mass * G * HIGH + 1e-9)).all():
        raise SpecError("Force must be between zero and six times body weight")
    if wire is not None and not ((wire >= .05) & (wire <= .4)).all():
        raise SpecError("Wire position must be within 0.05..0.40 of body height")


def _latent(w, body, force):
    rows = np.column_stack((body, force))
    h = ((np.log(rows + .001) - w["mu"]) / w["sd"]).astype(np.float32)
    for i in range(4):
        h = h @ w[f"w{i}"] + w[f"b{i}"]
        h = np.tanh(h) if i == 3 else h / (1. + np.exp(-h))
    return h if h.ndim == 2 else h[..., 0].T


def _tip(body, force, provider):
    w = arrays(f"tip_{provider}.npz")
    return (_latent(w, body, force)[:, 0] - w["threshold"]) * w["sign"] > 0


def _reach(body, force, wire, provider):
    w = arrays(f"reach_{provider}.npz")
    x = _latent(w, body, force) @ w["head"].T + w["bias"]
    return x.max(axis=1) >= wire


def _boundary(body, predicate):
    weight = body[:, 0] * G
    lo, hi = weight * LOW, weight * HIGH
    valid = ~predicate(lo) & predicate(hi)
    for _ in range(ROUNDS):
        mid = (lo + hi) * .5
        selected = predicate(mid)
        hi = np.where(selected, mid, hi)
        lo = np.where(selected, lo, mid)
    return hi, valid


def will_tip(body, force, *, provider):
    _validate(body, force)
    return {"tip": _tip(body, force, provider)}


def reaches_wire(body, force, wire, *, provider):
    _validate(body, force, wire)
    return {"reach": _reach(body, force, wire, provider)}


def critical_force(body, *, provider):
    _validate(body)
    x, valid = _boundary(body, lambda f: _tip(body, f, provider))
    return {"force": np.where(valid, x, 0.), "valid": valid}


def plan(body, wire):
    _validate(body, wire=wire)
    start, lower_ok = _boundary(body, lambda f: _reach(body, f, wire, "A"))
    stop, upper_ok = _boundary(body, lambda f: _tip(body, f, "B"))
    mid = (start + stop) * .5
    valid = lower_ok & upper_ok & (start < stop)
    valid &= _reach(body, mid, wire, "A") & ~_tip(body, mid, "B")
    return {"force": np.where(valid, mid, 0.), "valid": valid}


def bindings():
    for p in ("A", "B"):
        yield (FunctionSpec("hinge.will_tip", {"body": BODY, "force": FORCE}, {"tip": TIP},
                            provider=p, description="Independent tipping branch. Simulated bodies only."),
               partial(will_tip, provider=p))
        yield (FunctionSpec("hinge.reaches_wire", {"body": BODY, "force": FORCE, "wire": WIRE},
                            {"reach": REACH}, provider=p,
                            description="Any predicted horizontal position reaches a virtual line."),
               partial(reaches_wire, provider=p))
        yield (FunctionSpec("hinge.critical_force", {"body": BODY}, {"force": FORCE, "valid": VALID},
                            provider=p, description="Tipping boundary estimate. Ignore invalid forces."),
               partial(critical_force, provider=p))
    yield (FunctionSpec("hinge.plan", {"body": BODY, "wire": WIRE}, {"force": FORCE, "valid": VALID},
                        provider="hybrid", description="Simulated A contact and B tipping plan. Check valid first."),
           plan)
