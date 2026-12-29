"""Optional PyTorch inference adapter. The caller supplies a trusted model and explicit sites."""
from contextlib import contextmanager
from contextvars import ContextVar
import numpy as np

from .spec import SpecError


def _numpy(tensor):
    import torch
    if not torch.is_tensor(tensor):
        raise TypeError('Expected a dense PyTorch tensor')
    return tensor.detach().cpu().numpy().copy()


def _place(module):
    import torch
    return next((v.device for v in module.parameters()),
                next((v.device for v in module.buffers()),torch.device('cpu')))


def register_module(registry,spec,module,*,order=None,device=None):
    """Adapter for a frozen positional module with tensor, tuple or port-mapping results."""
    import torch
    if module.training:
        raise ValueError('Put the model in eval mode before binding')
    order=tuple(spec.inputs if order is None else order)
    if len(order)!=len(spec.inputs) or set(order)!=set(spec.inputs):
        raise SpecError('Specify every input exactly once')
    def run(**values):
        if module.training:
            raise RuntimeError('Inference provider was switched to training')
        target=_place(module) if device is None else device
        args=[torch.as_tensor(np.array(values[k],dtype=spec.inputs[k].dtype,copy=True),
                              device=target) for k in order]
        with torch.inference_mode():
            result=module(*args)
        if isinstance(result,dict):
            return {k:_numpy(v) for k,v in result.items()}
        seq=result if isinstance(result,(tuple,list)) else (result,)
        if len(seq)!=len(spec.outputs):
            raise SpecError('Wrong number of model results')
        return {k:_numpy(v) for k,v in zip(spec.outputs,seq)}
    return registry.register(spec,run)


@contextmanager
def intercept(model,site,*,transform=None,observe=None):
    """Tap or replace a known tensor output, only in this context. Always remove the hook."""
    import torch
    if model.training or (transform is None and observe is None):
        raise ValueError('Expected an evaluation model and at least one callback')
    layer=model.get_submodule(site)
    live=ContextVar('nfunc_intercept',default=False)
    def hook(_module,_args,out):
        if not live.get():
            return None
        if model.training or torch.is_grad_enabled():
            raise RuntimeError('Use torch.inference_mode() or torch.no_grad()')
        if not torch.is_tensor(out):
            raise TypeError('Only single tensor sites are supported')
        active=live.set(False)
        try:
            if observe is not None:
                observe(_numpy(out))
            if transform is None:
                return None
            updated=np.asarray(transform(_numpy(out)))
            if updated.shape!=tuple(out.shape) or not np.isfinite(updated).all():
                raise SpecError('Intervention changed shape or produced invalid data')
            value=torch.as_tensor(updated.copy(),device=out.device)
            if value.dtype!=out.dtype:
                raise SpecError('Intervention changed dtype')
            return value
        finally:
            live.reset(active)
    handle=layer.register_forward_hook(hook)
    token=live.set(True)
    try:
        yield
    finally:
        live.reset(token)
        handle.remove()


def patch(registry,name,*,provider=None,version=None):
    """Adapt a single-input, single-output NFunc binding to an activation transform."""
    binding=registry.bind(name,provider,version)
    if len(binding.spec.inputs)!=1 or len(binding.spec.outputs)!=1:
        raise SpecError('Expected a unary activation transform')
    key,=binding.spec.inputs
    result,=binding.spec.outputs
    if binding.spec.inputs[key]!=binding.spec.outputs[result]:
        raise SpecError('Expected the same tensor contract on both sides')
    return lambda value:binding(**{key:value})[result]
