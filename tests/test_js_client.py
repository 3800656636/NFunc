"""A separate JavaScript process discovers and calls the Python reference provider."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from nfunc import Registry, expose
from nfunc.bus import Broker, Node
from nfunc.models import register
from nfunc.remote import service_address


NODE = shutil.which("node")
CLIENT = Path(__file__).resolve().parents[1] / "examples" / "independent_client.mjs"


@unittest.skipUnless(NODE, "Requires Node.js to exercise the independent client")
class JavaScriptClient(unittest.TestCase):
    def invoke(self, broker):
        # The isolated working directory contains only the standalone source.
        with tempfile.TemporaryDirectory() as directory:
            shutil.copyfile(CLIENT, Path(directory)/CLIENT.name)
            env = dict(os.environ, NFUNC_PORT=str(broker.port), NFUNC_TOKEN=broker.token)
            for key in ("NODE_OPTIONS", "NODE_PATH", "PYTHONPATH"):
                env.pop(key, None)
            return subprocess.run([NODE, CLIENT.name], env=env, cwd=directory, timeout=15,
                                  text=True, capture_output=True)

    def test_call(self):
        r = Registry()
        register(r)
        with Broker() as b, Node("provider", port=b.port, token=b.token) as n:
            expose(n, r)
            p = self.invoke(b)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(json.loads(p.stdout), {"tip": [False, True]})

    def test_reject_contract_and_address_changes(self):
        r = Registry()
        register(r)
        spec = r.resolve("hinge.will_tip", "B")
        with Broker() as b, Node("provider", port=b.port, token=b.token) as n:
            for label in ("contract", "address"):
                doc = spec.to_dict()
                address = service_address(spec)
                if label == "contract":
                    doc["inputs"]["force"]["unit"] = "kN"
                else:
                    address += "unexpected"
                n.serve(address, lambda **kwargs: {}, spec=doc)
                result = self.invoke(b)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(label, result.stderr)
                n.unregister(address)
