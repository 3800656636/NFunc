"""Independent endpoints with the reference broker. Run from the installed examples folder."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import nfunc as nf
from nfunc.bus import Broker,Node,RemoteError
from nfunc.models import register
from nfunc.models._data import arrays
from nfunc.remote import service_address


def check(*,javascript=True):
    root=Path(__file__).resolve().parent
    native=nf.Registry()
    native.install(register)
    spec=native.resolve('hinge.will_tip','B')
    address=service_address(spec)
    plan=(nf.Program(spec.inputs).call('p',spec.name,{'body':'$body','force':'$force'},provider='B')
          .output(tip='p.tip').compile(native))
    data=arrays('fixtures.npz')
    x={'body':data['pairs'][:,:6],'force':data['pairs'][:,6]}
    expected=plan.run(**x)['tip']
    with tempfile.TemporaryDirectory() as work:
        weights=Path(nf.__file__).parent/'models/data/tip_B.npz'
        with Broker() as broker:
            env=dict(os.environ,NFUNC_PORT=str(broker.port),NFUNC_TOKEN=broker.token)
            env.pop('PYTHONPATH',None)
            env.pop('NODE_OPTIONS',None)
            shutil.copyfile(root/'independent_provider.py',Path(work)/'provider.py')
            if javascript:
                shutil.copyfile(root/'independent_client.mjs',Path(work)/'client.mjs')
            peer=subprocess.Popen([sys.executable,'-I','-B','provider.py',str(weights)],cwd=work,env=env,
                                  stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:
                with Node('conformance',port=broker.port,token=broker.token) as client:
                    client.wait_for_service(address,timeout=12)
                    remote=nf.Registry()
                    nf.connect(client,remote)
                    locked=json.loads(json.dumps(plan.to_dict()))
                    actual=nf.compile_program(locked,remote).run(**x)['tip']
                    np.testing.assert_array_equal(actual,expected)
                    np.testing.assert_array_equal(actual,data['native_B'])
                    try:
                        client.call(address,{'body':[[1,.3,.15,.8,1,.15]],'force':[-1.]})
                    except RemoteError:
                        rejected=True
                    else:
                        raise AssertionError('Bad input was accepted')
                result={'matched':int((actual==expected).sum()),'cases':len(actual),
                        'invalid_rejected':rejected,'fingerprint':spec.fingerprint,'address':address}
                if javascript:
                    node=shutil.which('node')
                    if node is None:
                        raise RuntimeError('Node.js required for the independent JS client')
                    out=subprocess.run([node,'client.mjs'],cwd=work,env=env,text=True,timeout=15,
                                       capture_output=True)
                    if out.returncode:
                        raise RuntimeError(out.stderr[:500])
                    observed=json.loads(out.stdout)
                    if observed!={'tip':[False,True]}:
                        raise AssertionError(observed)
                    result['javascript']=observed
            finally:
                broker.close()
                try:
                    peer.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    peer.kill()
                    peer.wait()
                    raise
            if peer.returncode:
                raise RuntimeError('Independent provider did not exit cleanly')
    return result


if __name__=='__main__':
    print(json.dumps(check(javascript='--python-only' not in sys.argv),indent=2))
