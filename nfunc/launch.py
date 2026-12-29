"""Managed local multi-process deployment from a restricted launch manifest."""
import os
import secrets
import subprocess
import sys
import time
from contextlib import contextmanager,ExitStack
from .spec import identifier,SpecError,_fields
from .remote import discover
from .bus import Broker,Node


def validate_launch(doc):
    _fields(doc,('format','nodes'),())
    if doc['format']!='nfunc.launch/1' or not isinstance(doc['nodes'],list) or not 1<=len(doc['nodes'])<=32:
        raise SpecError('Expected nfunc.launch/1 with 1..32 nodes')
    seen=set()
    functions=set()
    for item in doc['nodes']:
        _fields(item,('name','functions'),())
        name=identifier(item['name'])
        names=item['functions']
        if name in seen or not isinstance(names,list) or not names:
            raise SpecError('Unique node names and nonempty function arrays required')
        for function in names:
            identifier(function)
            if function in functions:
                raise SpecError(f'Multiple owners for {function}')
            functions.add(function)
        seen.add(name)
    return functions


def _stop(children):
    for child in children:
        if child.poll() is None:
            child.terminate()
    for child in children:
        try:
            child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


@contextmanager
def launch(doc,*,models=False,plugins=(),timeout=30,port=0,token=None,allowed_effects=()):
    """Yield a client connected to a temporary broker. Only CLI-specified plugins run."""
    need=validate_launch(doc)
    if not models and not plugins:
        raise ValueError('Choose --models or trusted --plugin providers')
    with ExitStack() as stack:
        broker=stack.enter_context(Broker(port=port,token=token or secrets.token_urlsafe(32)))
        client=stack.enter_context(Node('supervisor_'+secrets.token_hex(5),port=broker.port,token=broker.token))
        children=[]
        env=dict(os.environ,NFUNC_PORT=str(broker.port),NFUNC_TOKEN=broker.token)
        try:
            for item in doc['nodes']:
                args=[sys.executable,'-B','-m','nfunc','serve','--name',item['name'],'--quiet']
                if models:
                    args.append('--models')
                for plugin in plugins:
                    args.extend(['--plugin',plugin])
                for effect in allowed_effects:
                    args.extend(['--allow',effect])
                for fn in item['functions']:
                    args.extend(['--select',fn])
                children.append(subprocess.Popen(args,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)))
            ready={'/nfunc-launch/1/ready/'+i['name'] for i in doc['nodes']}
            limit=time.monotonic()+timeout
            while True:
                if any(c.poll() is not None for c in children):
                    raise RuntimeError('A provider exited before registration')
                if ready<=client.list_services().keys() and {s.name for s in discover(client)}>=need:
                    break
                if time.monotonic()>limit:
                    raise TimeoutError('Provider startup timeout')
                time.sleep(.04)
            yield client,broker,tuple(children)
        finally:
            # Unblock the children's event loops before escalating to termination.
            client.close()
            broker.close()
            until=time.monotonic()+1.5
            while any(c.poll() is None for c in children) and time.monotonic()<until:
                time.sleep(.03)
            _stop(children)
