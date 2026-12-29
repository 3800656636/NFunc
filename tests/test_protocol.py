from pathlib import Path
import json
import runpy
from nfunc import Registry,FunctionSpec
from nfunc.models import register
from nfunc.remote import service_address
from nfunc.bus._wire import decode
import shutil
import unittest


class ProtocolTest(unittest.TestCase):
    def test_published_vector(self):
        vector=Path(__file__).resolve().parents[1]/'examples'/'contract-vector.json'
        doc=json.loads(vector.read_text(encoding='utf8'))
        spec=FunctionSpec.from_dict(doc['spec'])
        self.assertEqual(spec.fingerprint,doc['fingerprint'])
        self.assertEqual(service_address(spec),doc['address'])
        r=Registry()
        r.install(register)
        actual=r.call(spec.name,doc['inputs'],provider=spec.provider,version=spec.version)
        self.assertEqual(actual['tip'].tolist(),doc['expected']['tip'])
        self.assertEqual(decode(json.dumps(doc['wire_output']).encode())['tip'].tolist(),doc['expected']['tip'])

    def test_external_endpoints(self):
        check=runpy.run_path(str(Path(__file__).resolve().parents[1]/'examples/check_interop.py'))['check']
        js=bool(shutil.which('node'))
        result=check(javascript=js)
        self.assertEqual(result['matched'],768)
        self.assertTrue(result['invalid_rejected'])
        self.assertEqual(result['fingerprint'],'afeaabec7d931e071dc646fdf02d6ec6905639e0394e422ec91361798c5c047c')
        if js:
            self.assertEqual(result['javascript'],{'tip':[False,True]})
