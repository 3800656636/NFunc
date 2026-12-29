import json
import unittest
from pathlib import Path
from dataclasses import replace

import numpy as np
from nfunc import (FunctionSpec, TensorSpec as T, SpecError, Registry, ResolveError,
                   Memory, Program, ExecutionError, compile_program, discover, expose, connect)
from nfunc.bus import Broker,Node
from nfunc.launch import validate_launch,launch
from nfunc.models import register
from nfunc import plugins

ROOT=Path(__file__).resolve().parents[1]
def fixture(name):
    return json.loads((ROOT/'examples'/name).read_text(encoding='utf8'))


class Contracts(unittest.TestCase):
    def setUp(self):
        self.t=T('float32',('B',3),'m','point')
        self.f=FunctionSpec('third.party',{'x':self.t},{'y':self.t})

    def test_contract_roundtrip(self):
        restored=FunctionSpec.from_dict(json.loads(json.dumps(self.f.to_dict())))
        self.assertEqual(self.f,restored)
        self.assertEqual(replace(self.f,provider='user').fingerprint,self.f.fingerprint)
        self.assertNotEqual(replace(self.f,effects=('io',)).fingerprint,self.f.fingerprint)
        for patch in [{'abi':'nfunc.function/2'},{'foo':1},{'version':'*'},{'provider':'bad id'},
                      {'outputs':{}},{'effects':['io','io']},{'effects':['code']}]:
            with self.assertRaises(SpecError):
                FunctionSpec.from_dict(dict(self.f.to_dict(),**patch))

    def test_shapes_and_dtype(self):
        self.assertFalse(T('float32',('N','N')).accepts(T('float32',(1,2))))
        self.assertFalse(self.t.accepts(replace(self.t,unit='cm')))
        self.assertFalse(self.t.accepts(replace(self.t,semantic='color')))
        for bad in ([[1,2]],['a'],[[1,2,np.nan]],[[True,1,2]],np.zeros((1,3),dtype=np.float64)):
            with self.assertRaises(SpecError):
                self.t.validate(bad)
        for bad in [1.2,True,257,-1]:
            with self.assertRaises(SpecError):
                T('uint8').validate(bad)
        with self.assertRaises(SpecError):
            T('float16').validate(1.e20)
        self.assertEqual(T('int64').validate(23),23)

    def test_plugins_and_alias(self):
        r=Registry()
        def handlers(stage):
            stage.register(self.f,lambda x:{'y':x*2})
        r.install(handlers)
        x=[[1.,2.,3.]]
        np.testing.assert_array_equal(r.call('third.party',{'x':x})['y'],[[2,4,6]])
        with self.assertRaises(ResolveError):
            r.install(handlers)
        r.register(replace(self.f,provider='new'),lambda x:{'y':x})
        with self.assertRaises(ResolveError):
            r.resolve('third.party')
        self.assertEqual(r.resolve('third.party','new').provider,'new')
        r.unregister('third.party','new')
        self.assertEqual(len(r.find(semantic='point')),1)
        things=Registry()
        self.assertEqual(len(plugins.load(things,'nfunc.models:register')),9)
        with self.assertRaises(SpecError):
            plugins.load(things,'../bad:f')

    def test_mutating_provider_cannot_alias(self):
        external=np.zeros((1,3),np.float32)
        def op(x):
            x+=1
            external[:]=x
            return {'y':external}
        r=Registry()
        r.register(self.f,op)
        plan=(Program({'x':self.t}).call('a',self.f.name,{'x':'$x'})
              .output(original='$x',next='a.y').compile(r))
        value=np.ones((1,3),np.float32)
        res=plan.run(x=value)
        external[:]=5
        np.testing.assert_array_equal(value,[[1.,1.,1.]])
        np.testing.assert_array_equal(res['original'],[[1.,1.,1.]])
        np.testing.assert_array_equal(res['next'],[[2.,2.,2.]])

    def test_transaction_and_binding(self):
        r=Registry(allowed_effects=())
        def bad(stage):
            stage.register(self.f,lambda x:{'y':x})
            raise RuntimeError('abort')
        with self.assertRaises(RuntimeError):
            r.install(bad)
        self.assertEqual(r.find(),[])
        r.register(replace(self.f,effects=('state',)),lambda x:{'y':x})
        with self.assertRaises(PermissionError):
            r.resolve('third.party')
        r.register(replace(self.f,name='shape'),lambda x:{'y':np.zeros((2,3),dtype=np.float32)})
        with self.assertRaises(SpecError):
            r.call('shape',{'x':[[1,2,3]]})
        r.register(FunctionSpec('port',{'self':T('int32')},{'answer':T('int32')}),
                   lambda **values:{'answer':values['self']})
        self.assertEqual(r.call('port',{'self':2})['answer'],2)


class State(unittest.TestCase):
    def test_transaction(self):
        t=T('int32',('B',))
        r=Registry()
        @r.function('add',inputs={'a':t,'b':t},outputs={'c':t})
        def add(a,b):
            if b[0]<0:
                raise ValueError('negative')
            return {'c':a+b}
        p=Program({'a':t,'b':t}).call('op','add',{'a':'$a','b':'$b'}).output(y='op.c').compile(r)
        m=Memory({'s':t},{'s':[0]})
        m.mount(r,'counter',p,read={'a':'s'},write={'s':'y'})
        self.assertEqual(r.resolve('counter').effects,('state',))
        self.assertEqual(r.call('counter',{'b':[3]})['y'][0],3)
        with self.assertRaises(ExecutionError):
            r.call('counter',{'b':[-1]})
        self.assertEqual(m.revision,1)
        snap=m.snapshot()
        snap['s'][0]=0
        self.assertEqual(m.read('s')[0],3)
        with self.assertRaises(RuntimeError):
            m.write({'s':[4]},expected_revision=0)
        with self.assertRaises(SpecError):
            m.write({'s':[1,2]})
        with self.assertRaises(SpecError):
            m.mount(r,'bad',p,read={'absent':'s'},write={})
        self.assertEqual(m.reset(),2)
        self.assertEqual(m.read('s')[0],0)


class System(unittest.TestCase):
    def test_lookup(self):
        t=T('int64')
        r=Registry()
        @r.function('custom.f',inputs={'number':t},outputs={'n':t})
        def f(number):
            return {'n':number*2}
        with Broker() as b,Node('src',port=b.port,token=b.token) as src,Node('use',port=b.port,token=b.token) as use:
            expose(src,r)
            self.assertEqual(discover(use),r.find())
            remote=Registry()
            connect(use,remote)
            self.assertEqual(remote.call('custom.f',{'number':4}),{'n':8})
            src.serve('/nfunc/1/fake',f,spec=r.find()[0].to_dict())
            with self.assertRaises(SpecError):
                discover(use)

    def test_distributed(self):
        local=Registry()
        local.install(register)
        with launch(fixture('workers.json'),models=True) as (node,broker,workers):
            remote=Registry()
            self.assertEqual(len(connect(node,remote)),9)
            self.assertEqual(len({p.pid for p in workers}),3)
            samples=np.random.default_rng(83).normal(0,.01,(2,19440)).astype('float32')
            for program,inputs in [('hinge',fixture('body.json')),('sound',{'samples':samples})]:
                p=compile_program(fixture(program+'.program.json'),local)
                q=compile_program(p.to_dict(),remote)
                actual=q.run(**inputs)
                for k,v in p.run(**inputs).items():
                    np.testing.assert_array_equal(v,actual[k])
        self.assertTrue(all(p.poll() is not None for p in workers))

    def test_manifest(self):
        d=fixture('workers.json')
        with self.assertRaises(SpecError):
            validate_launch(dict(d,cmd='not allowed'))
        d['nodes'].append(d['nodes'][0])
        with self.assertRaises(SpecError):
            validate_launch(d)


class Schemas(unittest.TestCase):
    def test_schemas(self):
        try:
            from jsonschema import Draft202012Validator as Validator
            from referencing import Registry as Resources,Resource
        except ImportError:
            self.skipTest('jsonschema and referencing not present')
        schemas={p.name.split('.')[0]:json.loads(p.read_text(encoding='utf8')) for p in (ROOT/'schemas').glob('*.json')}
        resources=Resources()
        for schema in schemas.values():
            Validator.check_schema(schema)
            resources=resources.with_resource(schema['$id'],Resource.from_contents(schema))
        def check(name,example):
            Validator(schemas[name],registry=resources).validate(example)
        r=Registry()
        r.install(register)
        check('catalog',r.catalog())
        check('launch',fixture('workers.json'))
        for name in ('hinge','sound'):
            doc=fixture(name+'.program.json')
            check('program',doc)
            plan=compile_program(doc,r)
            check('program',plan.to_dict())
            check('function',plan.as_spec('demo').to_dict())
