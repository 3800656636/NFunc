"""NFunc 1.0 contract objects. The core has no model-specific type or dispatcher."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from types import MappingProxyType
from collections.abc import Mapping
from typing import Any

import numpy as np

ABI = 'nfunc.function/1'
NAME = r'[A-Za-z_][A-Za-z0-9_.-]{0,126}'
PORT = r'[A-Za-z_][A-Za-z0-9_]{0,62}'
VERSION = r'(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)'
DTYPES = ('bool','int8','int16','int32','int64','uint8','uint16','uint32','uint64','float16','float32','float64')
EFFECTS = ('state','io','random','actuate')


class SpecError(ValueError):
    """An invalid declaration or a violated contract."""


def identifier(value, pattern=NAME):
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise SpecError(f'Invalid identifier {value!r} for {pattern}')
    return value


def _fields(d, mandatory, optional):
    if not isinstance(d, Mapping):
        raise SpecError('Object expected')
    missing = set(mandatory) - set(d)
    extra = set(d) - set(mandatory) - set(optional)
    if missing or extra:
        raise SpecError(f'Missing fields {missing}, unknown fields {extra}')


def _text(s, limit):
    if not isinstance(s, str) or len(s)>limit or '\x00' in s:
        raise SpecError(f'Expected a text field up to {limit} characters')


@dataclass(frozen=True)
class TensorSpec:
    dtype: str
    shape: tuple[int | str,...] = ()
    unit: str = ''
    semantic: str = ''

    def __post_init__(self):
        if not isinstance(self.dtype, str) or self.dtype not in DTYPES:
            raise SpecError(f'Unsupported dtype {self.dtype!r}')
        if not isinstance(self.shape,(list,tuple)) or len(self.shape)>16:
            raise SpecError('Expected shape of rank 0..16')
        for dim in self.shape:
            if isinstance(dim,str):
                identifier(dim,PORT)
            elif type(dim) is not int or not 0<=dim<2**31:
                raise SpecError(f'Invalid dimension {dim!r}')
        object.__setattr__(self,'shape',tuple(self.shape))
        _text(self.unit,128)
        _text(self.semantic,256)

    @classmethod
    def from_dict(cls, d):
        _fields(d,('dtype',),('shape','unit','semantic'))
        return cls(**d)

    def to_dict(self):
        return dict(dtype=self.dtype,shape=list(self.shape),unit=self.unit,semantic=self.semantic)

    def accepts(self, other):
        """Local compatibility. Unresolved symbols must also unify at execution."""
        if not isinstance(other,TensorSpec) or (self.dtype,self.unit,self.semantic)!=(
                other.dtype,other.unit,other.semantic) or len(self.shape)!=len(other.shape):
            return False
        # Unify equalities on both sides, with private symbol scopes.
        parent = {}
        def root(k):
            while k in parent:
                k=parent[k]
            return k
        for x,y in zip(self.shape, other.shape):
            a=root(x if type(x) is int else ('a',x))
            b=root(y if type(y) is int else ('b',y))
            if a==b:
                continue
            if type(a) is int and type(b) is int:
                return False
            if type(a) is int:
                a,b=b,a
            parent[a]=b
        return True

    def validate(self,value,bindings=None):
        """Normalize JSON data; never implicitly cast a typed ndarray."""
        dt = np.dtype(self.dtype)
        try:
            arr = np.asarray(value)
        except (TypeError,ValueError,OverflowError) as exc:
            raise SpecError('Expected a rectangular numeric tensor') from exc
        if isinstance(value,(np.ndarray,np.generic)):
            if arr.dtype!=dt:
                raise SpecError(f'Expected {dt}, got {arr.dtype}')
        else:
            if arr.size and (arr.dtype.kind not in {'b':'b','u':'iu','i':'iu','f':'iuf'}[dt.kind]):
                raise SpecError(f'Invalid scalar kind for {dt}')
            if isinstance(value,(list,tuple)) and arr.size:
                def check(v):
                    if isinstance(v,(list,tuple)):
                        for item in v:
                            check(item)
                    elif isinstance(v,(bool,np.bool_)) != (dt.kind=='b'):
                        raise SpecError('Booleans and numbers cannot be mixed')
                check(value)
            if dt.kind in 'ui' and arr.size:
                info=np.iinfo(dt)
                if int(arr.min())<info.min or int(arr.max())>info.max:
                    raise SpecError(f'Value out of range for {dt}')
            with np.errstate(over='ignore',invalid='ignore'):
                arr=arr.astype(dt,copy=False)
        if arr.ndim!=len(self.shape):
            raise SpecError(f'Expected {self.shape}, got {arr.shape}')
        if dt.kind=='f' and not np.isfinite(arr).all():
            raise SpecError('Non-finite tensor')
        bound=dict(bindings or {})
        for dim,n in zip(self.shape,arr.shape):
            expected=dim if type(dim) is int else bound.setdefault(dim,n)
            if n!=expected:
                raise SpecError(f'Dimension {dim} requires {expected}, got {n}')
        if bindings is not None:
            bindings.update(bound)
        return arr.item() if arr.ndim==0 else arr


def validate_ports(ports, values, bindings=None):
    _fields(values,ports,())
    bound=dict(bindings or {})
    result={}
    for name,port in ports.items():
        try:
            result[name]=port.validate(values[name],bound)
        except SpecError as exc:
            raise SpecError(f'Port {name}: {exc}') from exc
    if bindings is not None:
        bindings.update(bound)
    return result


@dataclass(frozen=True)
class FunctionSpec:
    name: str
    inputs: Mapping[str,TensorSpec]
    outputs: Mapping[str,TensorSpec]
    provider: str = 'local'
    version: str = '1.0.0'
    effects: tuple[str,...] = ()
    description: str = ''

    def __post_init__(self):
        identifier(self.name)
        identifier(self.provider)
        identifier(self.version,VERSION)
        _text(self.description,4096)
        for attr in ('inputs','outputs'):
            ports=getattr(self,attr)
            if not isinstance(ports,Mapping) or not all(identifier(k,PORT) and isinstance(v,TensorSpec)
                                                        for k,v in ports.items()):
                raise SpecError(f'Invalid {attr}')
            object.__setattr__(self,attr,MappingProxyType(dict(ports)))
        if not self.outputs:
            raise SpecError('At least one result port required')
        if (not isinstance(self.effects,(tuple,list)) or not all(e in EFFECTS for e in self.effects)
                or len(set(self.effects))!=len(self.effects)):
            raise SpecError('Unsupported or duplicate effect')
        object.__setattr__(self,'effects',tuple(sorted(self.effects)))

    @property
    def key(self):
        return self.name,self.provider,self.version

    @classmethod
    def from_dict(cls, d):
        _fields(d,('name','inputs','outputs'),('abi','provider','version','effects','description'))
        d=dict(d)
        if d.pop('abi',ABI)!=ABI:
            raise SpecError('Incompatible NFunc ABI')
        for attr in ('inputs','outputs'):
            if not isinstance(d[attr],Mapping):
                raise SpecError('Expected named ports')
            d[attr]={k:TensorSpec.from_dict(v) for k,v in d[attr].items()}
        return cls(**d)

    def to_dict(self):
        return dict(abi=ABI,name=self.name,version=self.version,provider=self.provider,
                    inputs={k:t.to_dict() for k,t in self.inputs.items()},
                    outputs={k:t.to_dict() for k,t in self.outputs.items()},
                    effects=list(self.effects),description=self.description)

    @property
    def fingerprint(self):
        d=self.to_dict()
        del d['provider'],d['description']
        raw=json.dumps(d,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
        return hashlib.sha256(raw).hexdigest()

    def validate_inputs(self, values, bindings=None):
        return validate_ports(self.inputs,values,bindings)

    def validate_outputs(self, values, bindings=None):
        return validate_ports(self.outputs,values,bindings)
