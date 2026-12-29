"""Bridge a typed registry and a trusted local NFunc bus."""
import hashlib
import json
from .spec import FunctionSpec, SpecError

PREFIX = '/nfunc/1/'


def service_address(spec):
    key = json.dumps([*spec.key,spec.fingerprint],separators=(',',':')).encode()
    # The address changes on any ABI change, including permissions.
    return PREFIX+hashlib.sha256(key).hexdigest()


def expose(node,registry,*,names=None):
    """Serve a snapshot of permitted implementations; close the node to unregister."""
    selected = None if names is None else set(names)
    bindings=[registry.bind(*s.key) for s in registry.find() if selected is None or s.name in selected]
    if selected and selected - {b.spec.name for b in bindings}:
        raise LookupError('Requested function is absent')
    existing=set(node.list_services())
    if any(service_address(b.spec) in existing for b in bindings):
        raise LookupError('At least one NFunc service already has an owner')
    owned=[]
    try:
        for binding in bindings:
            address=service_address(binding.spec)
            node.serve(address,binding,spec=binding.spec.to_dict())
            owned.append(address)
    except Exception:
        for address in reversed(owned):
            try:
                node.unregister(address)
            except (RuntimeError,TimeoutError):
                pass
        raise
    return [b.spec for b in bindings]


def discover(node):
    found={}
    for address,doc in node.list_services().items():
        if not address.startswith(PREFIX):
            continue
        spec=FunctionSpec.from_dict(doc)
        if address!=service_address(spec) or spec.key in found:
            raise SpecError(f'Conflicting service metadata for {spec.key}')
        found[spec.key]=spec
    return [found[k] for k in sorted(found)]


def connect(node,registry,*,timeout=10,names=None):
    """Import metadata and typed stubs. No remote Python is imported."""
    selected=None if names is None else set(names)
    def stub(spec):
        address=service_address(spec)
        def invoke(**values):
            return node.call(address,values,timeout=timeout)
        return invoke
    records=[s for s in discover(node) if selected is None or s.name in selected]
    if selected and selected-{s.name for s in records}:
        raise LookupError('Some requested functions were not found')
    registry.register_many((spec,stub(spec)) for spec in records)
    return records
