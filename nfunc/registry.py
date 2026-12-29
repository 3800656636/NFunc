"""In-process linking. Only explicitly installed handlers are executable."""
from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Callable
import numpy as np
from threading import RLock

from .spec import FunctionSpec, EFFECTS, SpecError


class ResolveError(LookupError):
    pass


@dataclass(frozen=True)
class Binding:
    spec: FunctionSpec
    handler: Callable
    lock: object

    def __call__(self, /, **inputs):
        symbols={}
        checked=self.spec.validate_inputs(inputs,symbols)
        def run():
            # A local call has the same value semantics as a serialized remote call.
            args={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in checked.items()}
            result=self.handler(**args)
            outputs=self.spec.validate_outputs(result,symbols)
            return {k:v.copy() if isinstance(v,np.ndarray) else v for k,v in outputs.items()}
        if self.lock is None:
            return run()
        with self.lock:
            return run()


class Registry:
    def __init__(self, *, allowed_effects=EFFECTS):
        self.allowed_effects=frozenset(allowed_effects)
        if not self.allowed_effects.issubset(EFFECTS):
            raise SpecError('Unknown effect policy')
        self._lock=RLock()
        self._table={}

    def register(self,spec,handler):
        self.register_many([(spec,handler)])
        return spec

    def register_many(self,entries):
        """Publish as a batch or leave the registry unchanged on conflicts."""
        additions={}
        for spec,fn in entries:
            if not isinstance(spec,FunctionSpec) or not callable(fn):
                raise TypeError('Expected a FunctionSpec and callable')
            if spec.key in additions:
                raise ResolveError(f'Duplicate {spec.key}')
            additions[spec.key]=Binding(spec,fn,RLock() if 'state' in spec.effects else None)
        with self._lock:
            conflicts=additions.keys() & self._table.keys()
            if conflicts:
                raise ResolveError(f'Already registered: {sorted(conflicts)}')
            self._table.update(additions)

    def install(self,plugin):
        """A trusted Python plugin provides register(registry)."""
        staged=Registry(allowed_effects=self.allowed_effects)
        plugin(staged)
        with staged._lock:
            additions=[(b.spec,b.handler) for b in staged._table.values()]
        self.register_many(additions)
        return [spec for spec,_ in additions]

    def function(self,name,*,inputs,outputs,provider='local',version='1.0.0',effects=(),description=''):
        """Decorator for trusted local Python functions returning a port dictionary."""
        def decorate(handler):
            self.register(FunctionSpec(name,inputs,outputs,provider,version,effects,description),handler)
            return handler
        return decorate

    def unregister(self,name,provider='local',version='1.0.0'):
        with self._lock:
            key=(name,provider,version)
            if key not in self._table:
                raise ResolveError(key)
            return self._table.pop(key).spec

    def find(self,name=None,*,provider=None,version=None,semantic=None):
        with self._lock:
            return [v.spec for _,v in sorted(self._table.items())
                    if (name is None or name==v.spec.name)
                    and (provider is None or provider==v.spec.provider)
                    and (version is None or version==v.spec.version)
                    and (semantic is None or any(t.semantic==semantic for t in v.spec.outputs.values()))]

    def bind(self,name,provider=None,version=None,*,fingerprint=None):
        with self._lock:
            specs=self.find(name,provider=provider,version=version)
            if not specs:
                raise ResolveError(f'No implementation of {name}, provider={provider}, version={version}')
            if len(specs)!=1:
                raise ResolveError(f'Ambiguous implementation for {name}: {[s.key for s in specs]}')
            spec=specs[0]
            if fingerprint is not None and spec.fingerprint!=fingerprint:
                raise ResolveError(f'Contract changed for {spec.key}')
            restricted=set(spec.effects)-self.allowed_effects
            if restricted:
                raise PermissionError(f'Blocked effects for {spec.key}: {sorted(restricted)}')
            return self._table[spec.key]

    def resolve(self,name,provider=None,version=None):
        return self.bind(name,provider,version).spec

    def call(self,name,inputs,*,provider=None,version=None):
        return self.bind(name,provider,version)(**inputs)

    def catalog(self):
        return {'format':'nfunc.catalog/1','functions':[s.to_dict() for s in self.find()]}
