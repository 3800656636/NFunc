"""Reserved extension points. No automatic reverse engineering or heterogeneous fusion."""
from dataclasses import dataclass
from typing import Protocol, Iterable
from .spec import FunctionSpec, TensorSpec


@dataclass(frozen=True)
class Candidate:
    spec: FunctionSpec
    site: str
    evidence: tuple[str,...]


class Extractor(Protocol):
    def discover(self,model,observations) -> Iterable[Candidate]: ...
    def extract(self,model,candidate:Candidate,registry) -> FunctionSpec: ...


class Fusion(Protocol):
    def propose(self,sources:tuple[TensorSpec,...],target:TensorSpec) -> Iterable[Candidate]: ...
    def materialize(self,candidate:Candidate,registry) -> FunctionSpec: ...
