"""One graph with three different invocation styles. Uses the included CPU models."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from pathlib import Path
import json
import numpy as np
import nfunc as nf
from nfunc.bus import Broker, Node
from nfunc.models import register
from nfunc.pipeline import serve_plan, batch_action, stream


def main():
    here=Path(__file__).resolve().parent
    r=nf.Registry()
    r.install(register)
    program=json.loads((here/'hinge.program.json').read_text(encoding='utf8'))
    plan=nf.compile_program(program,r)
    query=json.loads((here/'body.json').read_text(encoding='utf8'))
    with Broker() as b:
        args=dict(port=b.port,token=b.token)
        with Node('planner',**args) as worker, Node('client',**args) as client:
            serve_plan(worker,plan,'experiment.suggest')
            remote=nf.Registry()
            nf.connect(client,remote)
            value=remote.call('experiment.suggest',query)
            batch_action(worker,plan,'/batch')
            goal=client.start_action('/batch',{'items':[query,query]})
            print('progress',goal.feedback.get(timeout=5))
            second=goal.result(timeout=5)['items'][1]
            with client.subscribe('/prediction') as output,ThreadPoolExecutor(1) as pool:
                ready=Event()
                job=pool.submit(stream,worker,plan,'/body','/prediction',count=1,timeout=5,ready=ready.set)
                if not ready.wait(5):
                    raise TimeoutError('Subscription did not start')
                client.publish('/body',query)
                event=output.get(timeout=5)
                print(job.result(timeout=5))
            for key in value:
                np.testing.assert_array_equal(value[key],second[key])
                np.testing.assert_array_equal(value[key],event[key])
            print('service, action, topic:',value)


if __name__=='__main__':
    main()
