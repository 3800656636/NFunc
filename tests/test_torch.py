import unittest
import numpy as np

try:
    import torch
except ImportError:
    torch=None

from nfunc import Registry, TensorSpec, FunctionSpec, SpecError
from nfunc.torch_adapter import register_module, intercept, patch


@unittest.skipIf(torch is None,'Requires optional PyTorch')
class Torch(unittest.TestCase):
    def test_scope_and_restore(self):
        model=torch.nn.Sequential(torch.nn.Identity(),torch.nn.Linear(2,1,bias=False)).eval().requires_grad_(False)
        model[1].weight.copy_(torch.tensor([[2.,-1.]]))
        feature=TensorSpec('float32',('B',2))
        r=Registry()
        register_module(r,FunctionSpec('model',{'x':feature},{'y':TensorSpec('float32',('B',1))}),model)
        saved=model[1].weight.detach().clone()
        @r.function('muter',inputs={'h':feature},outputs={'h':feature})
        def mute(h):
            h[:,1]=0.
            return {'h':h}
        obs=[]
        def run():
            return r.call('model',{'x':[[2,3]]})['y'].item()
        self.assertEqual(run(),1)
        with intercept(model,'0',observe=obs.append,transform=patch(r,'muter')):
            self.assertEqual(run(),4)
        np.testing.assert_equal(obs[0],[[2,3]])
        self.assertEqual(run(),1)
        with self.assertRaises(SpecError):
            with intercept(model,'0',transform=lambda x:x[:,1]):
                run()
        self.assertEqual(run(),1)
        self.assertTrue(torch.equal(saved,model[1].weight))
        self.assertEqual(len(model[0]._forward_hooks),0)
