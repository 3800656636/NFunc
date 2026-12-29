from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class CommandLine(unittest.TestCase):
    def test_link_and_run(self):
        def invoke(*args,success=True):
            proc=subprocess.run([sys.executable,'-B','-m','nfunc',*args],cwd=ROOT,text=True,capture_output=True,timeout=60)
            if success:
                self.assertEqual(proc.returncode,0,proc.stderr)
                return json.loads(proc.stdout) if proc.stdout.strip() else {}
            self.assertEqual(proc.returncode,2)
        with tempfile.TemporaryDirectory() as d:
            plan=Path(d)/'plan.json'
            invoke('compile','examples/hinge.program.json','--models','-o',str(plan))
            invoke('check',str(plan),'--models')
            a=invoke('run',str(plan),'--models','--inputs','examples/body.json')
            b=invoke('launch','examples/workers.json','--run',str(plan),'--models','--inputs','examples/body.json')
            self.assertEqual(a,b)
            self.assertTrue(a['valid'][0])
            self.assertAlmostEqual(a['newtons'][0],4.7516588745,places=6)
            bad=Path(d)/'bad.json'
            bad.write_text('{"name":"a","name":"b"}',encoding='utf8')
            invoke('check',str(bad),success=False)
            invoke('run',str(plan),'--inputs','examples/body.json',success=False)

    def test_independent_plugin(self):
        env=dict(os.environ)
        with tempfile.TemporaryDirectory() as path:
            p=Path(path)
            (p/'external_lab.py').write_text(
                "from nfunc import TensorSpec as T\n"
                "def register(r):\n"
                "    @r.function('third.increase',inputs={'x':T('int32')},outputs={'y':T('int32')})\n"
                "    def op(x): return {'y':x+1}\n",encoding='utf8')
            env['PYTHONPATH']=str(p)+os.pathsep+env.get('PYTHONPATH','')
            result=subprocess.run([sys.executable,'-B','-m','nfunc','call','third.increase','--plugin',
                    'external_lab:register','--inputs','-'],input='{"x":41}',env=env,cwd=ROOT,
                    text=True,capture_output=True,timeout=20)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(result.stdout),{'y':42})
