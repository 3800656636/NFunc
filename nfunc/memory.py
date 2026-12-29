"""Typed, explicitly scoped recurrent memory for compiled plans and Python kernels."""
from __future__ import annotations
from threading import RLock
from dataclasses import replace
from types import MappingProxyType

import numpy as np
from .spec import PORT, identifier, TensorSpec, FunctionSpec, SpecError, validate_ports


def _copy(value):
    return value.copy() if isinstance(value,np.ndarray) else value


class Memory:
    """One instance per state stream. Named ports and state dimensions are fixed at creation."""
    def __init__(self,slots,initial):
        if not slots or not all(identifier(k,PORT) and isinstance(v,TensorSpec) for k,v in slots.items()):
            raise SpecError('Memory needs typed slots')
        self.slots=MappingProxyType(dict(slots))
        bound={}
        initial=validate_ports(self.slots,initial,bound)
        self._dimensions=bound
        self.slots=MappingProxyType({k:replace(v,shape=tuple(bound.get(d,d) for d in v.shape))
                                     for k,v in self.slots.items()})
        self._state={k:_copy(v) for k,v in initial.items()}
        self._initial=self._state.copy()
        self._revision=0
        self._lock=RLock()
        self._running=False

    @property
    def revision(self):
        with self._lock:
            return self._revision

    def snapshot(self):
        with self._lock:
            return {k:_copy(v) for k,v in self._state.items()}

    def read(self,slot):
        with self._lock:
            return _copy(self._state[slot])

    def _check(self,revision):
        if self._running:
            raise RuntimeError('Nested state updates are not allowed')
        if revision is not None and revision!=self._revision:
            raise RuntimeError('Stale memory revision')

    def write(self,changes,*,expected_revision=None):
        with self._lock:
            self._check(expected_revision)
            if not changes or set(changes)-self.slots.keys():
                raise SpecError('Empty write or unknown memory slot')
            values=validate_ports({k:self.slots[k] for k in changes},changes,self._dimensions.copy())
            self._state.update({k:_copy(v) for k,v in values.items()})
            self._revision+=1
            return self._revision

    def reset(self):
        return self.write(self._initial)

    def _bind(self,plan,read,write):
        dims={}
        for ports,links in ((plan.inputs,read.items()),(plan.outputs,((p,s) for s,p in write.items()))):
            for port,slot in links:
                if port not in ports or slot not in self.slots or not ports[port].accepts(self.slots[slot]):
                    raise SpecError(f'Incompatible memory link {slot} and {port}')
                for d,size in zip(ports[port].shape,self.slots[slot].shape):
                    if isinstance(d,str) and dims.setdefault(d,size)!=size:
                        raise SpecError(f'Conflicting extent for {d}')
        return dims

    def step(self,plan,inputs,*,read,write,expected_revision=None):
        """read maps input ports to slots. write maps slots to output ports."""
        with self._lock:
            self._check(expected_revision)
            if set(read)&set(inputs):
                raise SpecError('A memory input cannot also be supplied by the caller')
            dims=self._bind(plan,read,write)
            args={k:_copy(v) for k,v in inputs.items()}
            args.update({port:self.read(slot) for port,slot in read.items()})
            validate_ports(plan.inputs,args,dims)
            self._running=True
            try:
                results=plan.run(**args)
            finally:
                self._running=False
            if write:
                self.write({slot:results[p] for slot,p in write.items()})
            return results

    def mount(self,registry,name,plan,*,read,write,provider='memory',version='1.0.0'):
        """Expose one shared stream. Use distinct providers for independent streams."""
        read,write=dict(read),dict(write)
        dims=self._bind(plan,read,write)
        def fixed(t):
            return replace(t,shape=tuple(dims.get(d,d) for d in t.shape))
        spec=FunctionSpec(name,{k:fixed(v) for k,v in plan.inputs.items() if k not in read},
                          {k:fixed(v) for k,v in plan.outputs.items()},provider,version,tuple(set(plan.effects)|{'state'}))
        return registry.register(spec,lambda **x:self.step(plan,x,read=read,write=write))
