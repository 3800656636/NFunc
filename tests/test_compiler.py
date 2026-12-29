import json
import unittest

import numpy as np

from nfunc.compiler import CompileError, ExecutionError, Program, compile_program, PLAN
from nfunc.registry import Registry
from nfunc.spec import FunctionSpec, SpecError, TensorSpec


F = TensorSpec('float32')
N = TensorSpec('float32', ('N',), 'N', 'force')
FLAG = TensorSpec('bool')
I = TensorSpec('int32')


class CompilerTests(unittest.TestCase):
    def setUp(self):
        self.reg = Registry()
        self.trace = []

        @self.reg.function('net.encode', inputs={'x': N}, outputs={'score': N, 'ok': FLAG},
                           provider='netA')
        def encode(x):
            self.trace.append('encode')
            return dict(score=x*2, ok=bool(np.all(x > 0)))

        @self.reg.function('fallback', inputs={'x': N}, outputs={'y': N}, effects=('io',))
        def fallback(x):
            self.trace.append('fallback')
            return dict(y=-x)

    def example(self):
        return (Program({'x': N})
                .branch('select', 'nn.ok', 'nn.score', 'alt.y')
                .call('alt', 'fallback', {'x':'$x'})
                .call('nn', 'net.encode', {'x':'$x'})
                .output(y='select.value', positive='nn.ok'))

    def test_branch_lazy_output_cache_and_forward_references(self):
        p = self.example().compile(self.reg)
        self.assertEqual(self.trace, [])
        self.assertEqual(p.effects, ('io',))
        self.assertEqual(p.outputs['y'], N)
        result = p.run(x=[2,3])
        self.assertTrue(result['positive'])
        np.testing.assert_equal(result['y'], [4,6])
        self.assertEqual(self.trace, ['encode'])
        self.assertFalse(p.run(x=[-1])['positive'])
        self.assertEqual(self.trace, ['encode','encode','fallback'])

    def test_locked_roundtrip_and_explicit_relink(self):
        p = self.example().compile(self.reg)
        locked = json.loads(json.dumps(p.to_dict()))
        self.assertEqual(locked['format'], PLAN)
        second = FunctionSpec('net.encode', {'x':N}, {'score':N,'ok':FLAG}, provider='netB')
        self.reg.register(second, lambda x:dict(score=x,ok=False))
        with self.assertRaisesRegex(CompileError,'Ambiguous'):
            self.example().compile(self.reg)
        restored = compile_program(locked,self.reg)
        self.assertEqual(restored.to_dict(), locked)
        np.testing.assert_equal(restored.run(x=[3])['y'], [6])
        original = next(n for n in locked['nodes'] if n.get('call')=='net.encode')
        self.assertEqual(original['provider'], 'netA')
        self.assertEqual(original['version'], '1.0.0')
        self.assertEqual(original['fingerprint'], second.fingerprint)
        original['provider']='netB'
        np.testing.assert_equal(compile_program(locked,self.reg).run(x=[3])['y'], [-3])
        # to_dict() returns an isolated copy.
        np.testing.assert_equal(p.run(x=[3])['y'], [6])
        del original['fingerprint']
        with self.assertRaises(CompileError):
            compile_program(locked,self.reg)

    def test_stale_locks_block_execution_before_effects(self):
        p = self.example().compile(self.reg)
        self.reg.unregister('fallback')
        self.reg.register(FunctionSpec('fallback', {'x':N}, {'y':N}), lambda x:dict(y=x))
        with self.assertRaisesRegex(ExecutionError,'Contract changed'):
            p.run(x=[1])
        with self.assertRaises(CompileError):
            compile_program(p.to_dict(), self.reg)
        self.assertEqual(self.trace,[])

    def test_expose_as_function_and_effect_policy(self):
        with self.assertRaises(CompileError):
            self.example().compile(self.reg,allowed_effects=())
        p = self.example().compile(self.reg)
        self.reg.register(p.as_spec('predict','mixed'), p.run)
        q = Program({'v':N}).call('f','predict',{'x':'$v'}).output(y='f.y').compile(self.reg)
        self.assertEqual(q.effects,('io',))
        np.testing.assert_equal(q.run(v=[-2])['y'],[2])
        restricted = Registry(allowed_effects=())
        restricted.register(p.as_spec('predict','mixed'),p.run)
        with self.assertRaises(CompileError):
            compile_program(q.to_dict(), restricted)

    def test_type_constraints(self):
        def bind(t):
            return Program({'x':t}).call('a','net.encode',{'x':'$x'}).output(y='a.score')
        for wrong in [F, TensorSpec('float64',('N',),'N','force'),
                      TensorSpec('float32',('N',),'kg','force'),
                      TensorSpec('float32',('N',),'N','torque')]:
            with self.subTest(wrong=wrong), self.assertRaises(CompileError):
                bind(wrong).compile(self.reg)
        p = bind(N).compile(self.reg)
        for bad in [dict(x=np.array([2.],dtype=np.float64)), dict(x=[float('inf')]),
                    dict(x=[1],unexpected=2), dict(x=1), {}]:
            with self.assertRaises(SpecError):
                p.run(**bad)
        self.assertEqual(self.trace,[])

    def test_symbol_unification_across_nodes(self):
        vec = lambda n:TensorSpec('float32',(n,),'N','force')
        self.reg.register(FunctionSpec('pair',{'a':N,'b':N},{'v':N}), lambda a,b:dict(v=a+b))
        def program(a,b):
            return (Program({'x':vec(a),'y':vec(b)})
                    .call('n','net.encode',{'x':'$x'})
                    .call('p','pair',{'a':'n.score','b':'$y'}).output(z='p.v'))
        with self.assertRaisesRegex(CompileError,'conflicting dimensions'):
            program(3,4).compile(self.reg)
        p = program('B',4).compile(self.reg)
        self.assertEqual(p.inputs['x'].shape,(4,))
        self.assertEqual(p.outputs['z'].shape,(4,))
        q = program('B','C').compile(self.reg)
        self.assertEqual(q.inputs['x'].shape, q.inputs['y'].shape)
        with self.assertRaises(SpecError):
            q.run(x=[1],y=[1,2])
        self.assertEqual(self.trace,[])

    def test_same_symbol_has_distinct_call_scopes(self):
        p = (Program({'x':TensorSpec('float32',(1,),'N','force'),
                      'y':TensorSpec('float32',(2,),'N','force')})
             .call('a','net.encode',{'x':'$x'}).call('b','net.encode',{'x':'$y'})
             .output(a='a.score',b='b.score').compile(self.reg))
        self.assertEqual(p.outputs['a'].shape,(1,))
        self.assertEqual(p.outputs['b'].shape,(2,))
        np.testing.assert_equal(p.run(x=[1],y=[2,3])['b'],[4,6])

    def test_bounded_iteration_stop_and_carry(self):
        def step(i,limit):
            self.trace.append(i)
            return {'next':i+1, 'done':i+1>=limit}
        self.reg.register(FunctionSpec('step',{'i':I,'limit':I},{'next':I,'done':FLAG}),step)
        def build(**loop):
            return (Program({'limit':I}).constant('zero',0,I)
                    .call('search','step',{'limit':'$limit','i':'zero.value'},repeat=loop)
                    .output(result='search.next',ok='search.done').compile(self.reg))
        p = build(max_steps=5,carry={'i':'next'},until='done')
        self.assertEqual(p.run(limit=3),{'result':3,'ok':True})
        self.assertEqual(self.trace,[0,1,2])
        self.assertEqual(p.run(limit=10),{'result':5,'ok':False})
        for bad in [dict(max_steps=True,carry={}),dict(max_steps=0,carry={}),
                    dict(max_steps=10001,carry={}),dict(max_steps=4,carry={'i':'done'}),
                    dict(max_steps=1,carry={},until='next'),dict(max_steps=2,carry={'x':'next'})]:
            with self.subTest(bad=bad), self.assertRaises(CompileError):
                build(**bad)

    def test_ordered_effects_and_constants(self):
        p = (Program({}).constant('z', np.array([1,2],np.float32), N)
             .call('last','net.encode',{'x':'z.value'},after=['first'])
             .call('first','fallback',{'x':'z.value'})
             .output(a='last.ok',b='first.y').compile(self.reg))
        self.assertEqual(p.outputs['b'].shape,(2,))
        np.testing.assert_equal(p.run()['b'],[-1,-2])
        self.assertEqual(self.trace,['fallback','encode'])

    def test_inline_data_only(self):
        bad = [
            {'inputs':{}, 'nodes':[], 'outputs':{'r':'$x'}},
            {'inputs':{}, 'nodes':[], 'outputs':{}, 'eval':'forbidden'},
            {'inputs':{}, 'nodes':[{'id':'p','script':'forbidden'}], 'outputs':{'y':'p.z'}},
            Program({'x':F}).branch('a','$x','$x','$x').output(v='a.value'),
            Program({'x':F}).constant('a',float('nan'),F).output(v='a.value'),
            Program({'x':N}).call('a','net.encode',{'x':'$x'}).output(v='a.typo'),
            Program({'x':N}).call('a','net.encode',{'x':'$x'}).output(v='$x'),
            Program({'x':N}).call('a','net.encode',{'x':'b.score'}).output(v='a.ok'),
            Program({'x':N}).call('a','net.encode',{}).output(v='a.ok'),
            Program({'x':N}).call('a','net.encode',{'x':'$x'},after=['a']).output(v='a.ok'),
            Program({'x':N}).constant('a',0,I).constant('a',1,I).output(v='a.value')
        ]
        for i,graph in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(CompileError):
                compile_program(graph,self.reg)
        self.assertEqual(self.trace,[])

    def test_runtime_error_context(self):
        def broken():
            raise RuntimeError('failed')
        self.reg.register(FunctionSpec('broken', {}, {'y':I}), broken)
        p = Program({}).call('named','broken',{}).output(y='named.y').compile(self.reg)
        with self.assertRaisesRegex(ExecutionError,'named.*failed'):
            p.run()

    def test_long_chain_and_no_recursion(self):
        self.reg.register(FunctionSpec('add',{'x':I},{'y':I}),lambda x:{'y':x+1})
        p=Program({'x':I})
        previous='$x'
        for i in range(1100):
            p.call(f's{i}','add',{'x':previous})
            previous=f's{i}.y'
        self.assertEqual(p.output(y=previous).compile(self.reg).run(x=0), {'y':1100})


if __name__ == '__main__':
    unittest.main()
