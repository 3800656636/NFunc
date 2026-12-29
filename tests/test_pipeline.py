import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import nfunc as nf
from nfunc.bus import Broker,Node
from nfunc.pipeline import serve_plan,batch_action,stream


class GraphTest(unittest.TestCase):
    def test_three_routes(self):
        t=nf.TensorSpec('float32')
        r=nf.Registry()
        @r.function('squared',inputs={'v':t},outputs={'s':t})
        def f(v):
            return {'s':v*v}
        plan=nf.Program({'v':t}).call('op','squared',{'v':'$v'}).output(y='op.s').compile(r)
        with Broker() as b,Node('src',port=b.port,token=b.token) as src,Node('use',port=b.port,token=b.token) as use:
            serve_plan(src,plan,'square')
            new=nf.Registry()
            nf.connect(use,new)
            self.assertEqual(new.call('square',{'v':-2}),{'y':4})
            batch_action(src,plan,'batch')
            goal=use.start_action('batch',{'items':[{'v':-2},{'v':3}]})
            self.assertEqual(goal.result(5),{'items':[{'y':4},{'y':9}]})
            self.assertEqual(goal.feedback.get(5)['completed'],1)
            with use.subscribe('out') as output,ThreadPoolExecutor(1) as pool:
                ready=Event()
                job=pool.submit(stream,src,plan,'in','out',count=1,timeout=4,ready=ready.set)
                self.assertTrue(ready.wait(3))
                use.publish('in',{'v':-2})
                self.assertEqual(output.get(5),{'y':4})
                self.assertEqual(job.result(5),{'processed':1,'dropped':0})
            with self.assertRaises(ValueError):
                stream(src,plan,'in','in')

    def test_slot_specialization(self):
        t=nf.TensorSpec('float32',('N',))
        mem=nf.Memory({'a':t},{'a':[1.,2.]})
        bad=nf.Program({'x':nf.TensorSpec('float32',(3,))}).output(y='$x').compile(nf.Registry())
        with self.assertRaises(nf.SpecError):
            mem.mount(nf.Registry(),'bad',bad,read={},write={'a':'y'})
        plain=nf.Program({'x':t}).output(y='$x').compile(nf.Registry())
        r=nf.Registry()
        f=mem.mount(r,'good',plain,read={},write={'a':'y'})
        self.assertEqual(f.inputs['x'].shape,(2,))
        r.call('good',{'x':[2.,3.]})
        self.assertEqual(mem.revision,1)
