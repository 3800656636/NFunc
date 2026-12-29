"""The same locked program, with local or independently hosted implementations."""
import json
from pathlib import Path
import numpy as np
import nfunc as nf
from nfunc.launch import launch
from nfunc.models import register

BASE = Path(__file__).resolve().parent


def read(path):
    return json.loads((BASE/path).read_text(encoding='utf8'))


def main():
    local=nf.Registry(allowed_effects=())
    local.install(register)
    # Synthetic inputs only. This example checks transport, not sound recognition accuracy.
    samples=np.random.default_rng(42).standard_normal((4,19440)).astype(np.float32)*.05
    with launch(read('workers.json'),models=True) as (node,broker,workers):
        remote=nf.Registry(allowed_effects=())
        specs=nf.connect(node,remote)
        print('Nodes:',node.list_nodes(),'process ids:',[p.pid for p in workers])
        print('Discovered',len(specs),'implementations')
        for program,values in [('sound.program.json',dict(samples=samples)),('hinge.program.json',read('body.json'))]:
            plan=nf.compile_program(read(program),local)
            expected=plan.run(**values)
            live=nf.compile_program(plan.to_dict(),remote)
            result=live.run(**values)
            for key,value in result.items():
                np.testing.assert_array_equal(value,expected[key])
            print(program, {k:v.tolist() for k,v in result.items()})
    assert all(p.poll() is not None for p in workers)
    print('Matched both local programs. All workers exited.')


if __name__=='__main__':
    main()
