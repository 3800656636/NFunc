"""Typed graph compiler for local, remote and composite NFunc bindings.

The input is a data language. No operator imports, Python source or object
deserialization is performed. The embedding application provides a registry.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from graphlib import CycleError, TopologicalSorter
from types import MappingProxyType

import numpy as np

from .spec import (EFFECTS, PORT, VERSION, FunctionSpec, SpecError, TensorSpec,
                   identifier, validate_ports)

PROGRAM = 'nfunc.program/1'
PLAN = 'nfunc.plan/1'
MAX_STEPS = 10_000
MAX_NODES = 4_096


class CompileError(ValueError):
    """A malformed, ambiguous, unresolvable or ill-typed graph."""


class ExecutionError(RuntimeError):
    """An error in a linked operation, including a changed contract."""


def _check(data, required, optional=()):
    if not isinstance(data, dict):
        raise CompileError('Expected an object')
    missing = set(required) - data.keys()
    extra = data.keys() - set(required) - set(optional)
    if missing or extra:
        raise CompileError(f'Missing fields {sorted(missing)}, unknown fields {sorted(extra)}')


def _ports(data):
    if not isinstance(data, dict):
        raise CompileError('Expected a mapping of port names')
    for key in data:
        identifier(key, PORT)
    return data


def _port_dict(port):
    return port.to_dict() if isinstance(port, TensorSpec) else port


class _Dimensions:
    """Unify dimensional equations, giving each call a fresh variable scope."""
    def __init__(self):
        self.parents = {}
        self.labels = {}
        self.reserved = set()
        self.counter = 0

    def _root(self, scope, dim):
        key = dim if type(dim) is int else (scope, dim)
        while key in self.parents:
            parent = self.parents[key]
            self.parents[key] = self.parents.get(parent, parent)
            key = self.parents[key]
        return key

    def connect(self, lhs, rhs, context):
        left, a = lhs
        right, b = rhs
        if not a.accepts(b):
            raise CompileError(f'{context}: incompatible ports {a} and {b}')
        for x, y in zip(a.shape, b.shape):
            k, v = self._root(left, x), self._root(right, y)
            if k == v:
                continue
            if type(k) is int:
                if type(v) is int:
                    raise CompileError(f'{context}: conflicting dimensions {k} and {v}')
                k, v = v, k
            self.parents[k] = v

    def _label(self, scope, dim):
        key = self._root(scope, dim)
        if type(key) is int:
            return key
        if key not in self.labels:
            if scope == '':
                label = dim
            else:
                while f'_d{self.counter}' in self.reserved:
                    self.counter += 1
                label = f'_d{self.counter}'
            self.labels[key] = label
            self.reserved.add(label)
        return self.labels[key]

    def resolve(self, scope, spec):
        shape = tuple(self._label(scope, d) for d in spec.shape)
        return TensorSpec(spec.dtype, shape, spec.unit, spec.semantic)


def _dependencies(node, pinned):
    """Validate syntax before sorting. Both arms must be type-checked."""
    required = ('id',)
    after = node.get('after', [])
    if not isinstance(after, list):
        raise CompileError('after must be an array of node ids')
    deps = [identifier(x) for x in after]
    refs = []
    if 'call' in node:
        required += ('call', 'args')
        locks = ('provider', 'version', 'fingerprint')
        _check(node, required + (locks if pinned else ()), locks + ('repeat', 'after'))
        identifier(node['call'])
        if 'provider' in node:
            identifier(node['provider'])
        if 'version' in node:
            identifier(node['version'], VERSION)
        if 'fingerprint' in node and not isinstance(node['fingerprint'], str):
            raise CompileError('Expected a fingerprint string')
        refs = list(_ports(node['args']).values())
    elif 'if' in node:
        _check(node, required + ('if', 'then', 'else'), ('after',))
        refs = [node[k] for k in ('if', 'then', 'else')]
    else:
        _check(node, required + ('const', 'type'), ('after',))
    for ref in refs:
        if not isinstance(ref, str):
            raise CompileError('References must be strings')
        if ref.startswith('$'):
            identifier(ref[1:], PORT)
        else:
            source, _, port = ref.rpartition('.')
            deps.append(identifier(source))
            identifier(port, PORT)
    return deps


def _order(nodes, outputs, pinned):
    if not isinstance(nodes, list) or len(nodes) > MAX_NODES:
        raise CompileError(f'nodes must be an array of up to {MAX_NODES} operations')
    index, graph = {}, {}
    for n in nodes:
        if not isinstance(n, dict) or 'id' not in n:
            raise CompileError('Every node needs an id')
        key = identifier(n['id'])
        if key in graph:
            raise CompileError(f'Duplicate node {key}')
        index[key] = n
        graph[key] = _dependencies(n, pinned)
    for key, deps in graph.items():
        for name in deps:
            if name not in graph:
                raise CompileError(f'{key}: missing dependency {name}')
    try:
        ordered = list(TopologicalSorter(graph).static_order())
    except CycleError as exc:
        raise CompileError(f'Cyclic program: {exc.args[1]}') from exc
    live = set()
    for ref in outputs.values():
        if not isinstance(ref, str):
            raise CompileError('Expected an output reference')
        if not ref.startswith('$'):
            live.add(ref.rpartition('.')[0])
    for key in reversed(ordered):
        if key in live:
            live.update(graph[key])
    if graph.keys() - live:
        raise CompileError(f'Unreachable nodes: {sorted(graph.keys() - live)}')
    return [index[key] for key in ordered]


def _require_flag(spec):
    if spec.dtype != 'bool' or spec.shape or spec.unit:
        raise CompileError(f'Expected a unitless scalar bool, got {spec}')


def _loop(loop, spec, key, dims):
    _check(loop, ('max_steps', 'carry'), ('until',))
    steps = loop['max_steps']
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise CompileError(f'{key}: max_steps must be in [1, {MAX_STEPS}]')
    for dest, source in _ports(loop['carry']).items():
        identifier(source, PORT)
        if dest not in spec.inputs or source not in spec.outputs:
            raise CompileError(f'{key}: invalid carry {source} -> {dest}')
        dims.connect((key, spec.inputs[dest]), (key, spec.outputs[source]), key + '.carry')
    if 'until' in loop:
        stop = identifier(loop['until'], PORT)
        if stop not in spec.outputs:
            raise CompileError(f'{key}: missing stop signal {stop}')
        _require_flag(spec.outputs[stop])


def _bind(registry, node):
    return registry.bind(node['call'], node.get('provider'), node.get('version'),
                         fingerprint=node.get('fingerprint'))


def _compile(program, registry, allowed_effects):
    _check(program, ('inputs', 'outputs', 'nodes'), ('format',))
    fmt = program.get('format', PROGRAM)
    if fmt not in (PROGRAM, PLAN):
        raise CompileError(f'Unknown format {fmt!r}')
    ports = _ports(program['inputs'])
    outputs = _ports(program['outputs'])
    if not outputs:
        raise CompileError('Program needs at least one output')
    order = _order(program['nodes'], outputs, fmt == PLAN)
    permitted = frozenset(EFFECTS if allowed_effects is None else allowed_effects)
    if not permitted.issubset(EFFECTS):
        raise CompileError('Unknown effect policy')
    effects = set()
    dims = _Dimensions()
    arguments = {k: TensorSpec.from_dict(v) for k, v in ports.items()}
    refs = {'$'+k: ('', value) for k, value in arguments.items()}

    def lookup(ref):
        if ref not in refs:
            raise CompileError(f'Unresolved reference {ref!r}')
        return refs[ref]

    for n in order:
        key = n['id']
        if 'call' in n:
            sig = _bind(registry, n).spec
            if set(sig.effects) - permitted:
                raise CompileError(f'{key}: blocked effects {sig.effects}')
            effects.update(sig.effects)
            n.update(provider=sig.provider, version=sig.version, fingerprint=sig.fingerprint)
            _check(n['args'], sig.inputs)
            for port, arg in n['args'].items():
                dims.connect((key, sig.inputs[port]), lookup(arg), key+'.'+port)
            if 'repeat' in n:
                _loop(n['repeat'], sig, key, dims)
            for port, output in sig.outputs.items():
                refs[key+'.'+port] = key, output
        elif 'if' in n:
            _require_flag(lookup(n['if'])[1])
            yes, no = lookup(n['then']), lookup(n['else'])
            dims.connect(yes, no, key+'.value')
            refs[key+'.value'] = yes
        else:
            declared = TensorSpec.from_dict(n['type'])
            val = declared.validate(n['const'])
            spec = TensorSpec(declared.dtype, np.shape(val), declared.unit, declared.semantic)
            n['type'] = spec.to_dict()
            refs[key+'.value'] = key, spec

    # Resolve public inputs first to retain their symbol names where possible.
    inputs = {k: dims.resolve('', arguments[k]) for k in sorted(arguments)}
    port_types = {ref: dims.resolve(*refs[ref]) for ref in sorted(refs)}
    results = {name: dims.resolve(*lookup(ref)) for name, ref in outputs.items()}
    locked = {'format': PLAN, 'inputs': {k: s.to_dict() for k, s in arguments.items()},
              'outputs': outputs, 'nodes': order}
    return Plan(locked, registry, inputs, results, port_types, tuple(sorted(effects)))


def compile_program(program, registry, *, allowed_effects=None):
    """Link a JSON program (or previously locked plan) without invoking providers."""
    try:
        if isinstance(program, Program):
            program = program.to_dict()
        return _compile(json.loads(json.dumps(program, allow_nan=False)), registry, allowed_effects)
    except CompileError:
        raise
    except (ValueError, LookupError, PermissionError, TypeError, OverflowError, RecursionError) as exc:
        raise CompileError(str(exc)) from exc


class Plan:
    """Compiled, serializable graph. Each invocation has its own evaluation cache."""
    def __init__(self, locked, registry, inputs, outputs, port_types, effects):
        self._locked = locked
        self._registry = registry
        self._ports = port_types
        self._index = {n['id']: n for n in locked['nodes']}
        self.inputs = MappingProxyType(inputs)
        self.outputs = MappingProxyType(outputs)
        self.effects = effects

    def as_spec(self, name, provider='local', version='1.0.0', description=''):
        return FunctionSpec(name, self.inputs, self.outputs, provider, version, self.effects, description)

    def to_dict(self):
        return json.loads(json.dumps(self._locked, allow_nan=False))

    def run(self, /, **inputs):
        """Compute requested outputs in lexical order. Evaluate only selected branches."""
        symbols = {}
        checked = validate_ports(self.inputs, inputs, symbols)
        values = {'$'+k: v for k, v in checked.items()}
        done = set()
        stage = 'link'
        try:
            bindings = {k: _bind(self._registry, n) for k, n in self._index.items() if 'call' in n}

            def compute(node):
                nonlocal stage
                key = node['id']
                for dep in node.get('after', ()):
                    yield dep
                if 'call' in node:
                    args = {}
                    for arg, ref in sorted(node['args'].items()):
                        if ref not in values:
                            yield ref.rpartition('.')[0]
                        args[arg] = values[ref]
                    repeat = node.get('repeat', {})
                    for i in range(repeat.get('max_steps', 1)):
                        stage = f'{key} ({node["call"]}, step {i+1})'
                        out = bindings[key](**args)
                        for port, value in out.items():
                            dest = key+'.'+port
                            values[dest] = self._ports[dest].validate(value, symbols)
                        if 'until' in repeat and out[repeat['until']]:
                            break
                        args.update({arg: out[port] for arg, port in repeat.get('carry', {}).items()})
                elif 'if' in node:
                    ref = node['if']
                    if ref not in values:
                        yield ref.rpartition('.')[0]
                    arm = node['then'] if values[ref] else node['else']
                    if arm not in values:
                        yield arm.rpartition('.')[0]
                    values[key+'.value'] = values[arm]
                else:
                    stage = key
                    dest = key+'.value'
                    values[dest] = self._ports[dest].validate(node['const'], symbols)

            result = {}
            for name, ref in sorted(self._locked['outputs'].items()):
                if ref not in values:
                    # Explicit demand stack avoids recursion depth limits on long pipelines.
                    root = ref.rpartition('.')[0]
                    stack = [(root, compute(self._index[root]))]
                    while stack:
                        key, pending = stack[-1]
                        dep = next(pending, None)
                        if dep is None:
                            done.add(key)
                            stack.pop()
                        elif dep not in done:
                            stack.append((dep, compute(self._index[dep])))
                result[name] = values[ref]
            return validate_ports(self.outputs, result, symbols)
        except Exception as exc:
            raise ExecutionError(f'{stage}: {exc}') from exc


class Program:
    """Fluent front end. All operations lower to the same public JSON language."""
    def __init__(self, inputs):
        self._data = {'format': PROGRAM, 'inputs': {k: _port_dict(v) for k, v in inputs.items()},
                      'nodes': [], 'outputs': {}}

    def _append(self, node, after):
        if after is not None:
            node['after'] = after
        self._data['nodes'].append(node)
        return self

    def call(self, id, name, args, *, provider=None, version=None, repeat=None, after=None):
        node = {'id': id, 'call': name, 'args': args}
        for key, value in [('provider', provider), ('version', version), ('repeat', repeat)]:
            if value is not None:
                node[key] = value
        return self._append(node, after)

    def branch(self, id, condition, then, otherwise, *, after=None):
        return self._append({'id': id, 'if': condition, 'then': then, 'else': otherwise}, after)

    def constant(self, id, value, spec, *, after=None):
        if isinstance(value, (np.ndarray, np.generic)):
            value = value.tolist()
        return self._append({'id': id, 'const': value, 'type': _port_dict(spec)}, after)

    def output(self, /, **ports):
        self._data['outputs'].update(ports)
        return self

    def to_dict(self):
        return json.loads(json.dumps(self._data, allow_nan=False))

    def compile(self, registry, *, allowed_effects=None):
        return compile_program(self, registry, allowed_effects=allowed_effects)
