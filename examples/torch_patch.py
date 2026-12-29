"""Explicitly select one intermediate site. No extraction, gradient or learned alignment."""
import torch
import numpy as np
from nfunc import FunctionSpec, Registry, TensorSpec
from nfunc.torch_adapter import intercept, patch, register_module


def main():
    model=torch.nn.Sequential(torch.nn.Identity(),torch.nn.Linear(2,1,bias=False)).eval()
    with torch.no_grad():
        model[1].weight.copy_(torch.tensor([[2.,-1.]]))
    model.requires_grad_(False)
    r=Registry()
    feature=TensorSpec('float32',('B',2),semantic='demo.feature')
    register_module(r,FunctionSpec('toy',{'x':feature},{'y':TensorSpec('float32',('B',1))}),model)
    @r.function('mute_second',inputs={'x':feature},outputs={'y':feature})
    def mute(x):
        return {'y':x*np.array([1,0],np.float32)}
    def run():
        return r.call('toy',{'x':[[2.,3.]]})['y'].item()
    captured=[]
    before=run()
    with intercept(model,'0',observe=captured.append,transform=patch(r,'mute_second')):
        inside=run()
    after=run()
    print('observed',captured[0],'before/inside/after',before,inside,after)
    assert (before,inside,after)==(1.,4.,1.)


if __name__=='__main__':
    main()
