"""CLI front end. JSON programs never grant permission to import plugins."""
from __future__ import annotations
import argparse
import json
import os
import secrets
import sys
import time
from contextlib import ExitStack
from pathlib import Path
import numpy as np

from . import __version__, Registry, FunctionSpec, compile_program, expose, connect
from . import plugins
from .bus import Broker,Node
from .launch import launch,validate_launch
from .spec import EFFECTS


def _pairs(pairs):
    out={}
    for name,value in pairs:
        if name in out:
            raise ValueError(f'Duplicate JSON key {name}')
        out[name]=value
    return out


def read(path):
    if not path:
        return {}
    text=sys.stdin.read() if path=='-' else Path(path).read_text(encoding='utf-8-sig')
    def invalid(x):
        raise ValueError(f'Invalid JSON number {x}')
    return json.loads(text,object_pairs_hook=_pairs,parse_constant=invalid)


def emit(data,out=None):
    def encode(v):
        if isinstance(v,(np.ndarray,np.generic)):
            return v.tolist()
        raise TypeError(f'Unsupported output {type(v)}')
    text=json.dumps(data,default=encode,ensure_ascii=False,indent=2,allow_nan=False)
    if out:
        Path(out).write_text(text+'\n',encoding='utf8')
    else:
        print(text,flush=True)


def _parser():
    p=argparse.ArgumentParser(prog='nfunc',description='NFunc typed neural function toolkit')
    p.add_argument('--version',action='version',version=__version__)
    commands=p.add_subparsers(dest='op',required=True)
    def cmd(key,help,*,local=False,bus=False,remote=False):
        sub=commands.add_parser(key,help=help)
        if local:
            sub.add_argument('--models',action='store_true',help='Load bundled example providers')
            sub.add_argument('--plugin',action='append',default=[],help='Trusted installed plugin or module:register')
            sub.add_argument('--allow',choices=EFFECTS,action='append',default=[],help='Explicitly permit this effect')
        if remote:
            sub.add_argument('--remote',action='store_true',help='Also import functions discovered on NFUNC_PORT')
        if bus or remote:
            sub.add_argument('--port',type=int,default=None,help='Local broker port, defaults to NFUNC_PORT')
            sub.add_argument('--timeout',type=float,default=30.)
        return sub
    cmd('plugins','List installed entry points without loading them')
    s=cmd('check','Check a function, catalog, launch file, program or plan',local=True,remote=True)
    s.add_argument('file')
    s=cmd('catalog','Print the discovered function catalog',local=True,remote=True)
    s.add_argument('-o','--out')
    s=cmd('compile','Validate and link a JSON program',local=True,remote=True)
    s.add_argument('program')
    s.add_argument('-o','--out')
    for op in ('run','call'):
        s=cmd(op,'Execute a program or plan' if op=='run' else 'Invoke a named function',local=True,remote=True)
        s.add_argument('target')
        s.add_argument('--inputs',help='JSON input path or - for stdin')
        s.add_argument('-o','--out')
        if op=='call':
            s.add_argument('--provider')
            s.add_argument('--function-version')
    cmd('broker','Run a local broker, NFUNC_TOKEN required',bus=True)
    cmd('graph','Describe a running broker',bus=True)
    s=cmd('serve','Serve a registry until interrupted',local=True,bus=True)
    s.add_argument('--name',required=True)
    s.add_argument('--select',action='append')
    s.add_argument('--quiet',action='store_true')
    s=cmd('launch','Start a broker and isolated worker processes',local=True,bus=True)
    s.add_argument('manifest')
    s.add_argument('--run',help='Run a plan on those workers and shut down')
    s.add_argument('--inputs')
    s.add_argument('-o','--out')
    s=cmd('stream','Connect a program between two topics',local=True,remote=True)
    s.add_argument('program')
    s.add_argument('source')
    s.add_argument('target')
    s.add_argument('--name',required=True)
    s.add_argument('--count',type=int)
    s.add_argument('--queue',type=int,default=16)
    s=cmd('host','Expose a compiled program as a service and a batch action',local=True,remote=True)
    s.add_argument('program')
    s.add_argument('--name',required=True)
    s.add_argument('--function',required=True)
    s=cmd('publish','Publish a JSON value to one topic',bus=True)
    s.add_argument('topic')
    s.add_argument('file')
    s=cmd('echo','Subscribe to a topic',bus=True)
    s.add_argument('topic')
    s.add_argument('--count',type=int,default=1)
    s=cmd('record','Record bus topics to a file',bus=True)
    s.add_argument('file')
    s.add_argument('topics',nargs='+')
    s.add_argument('--seconds',type=float,required=True)
    s=cmd('replay','Replay a recording',bus=True)
    s.add_argument('file')
    s.add_argument('--speed',type=float,default=1.)
    s=cmd('action','Run a registered action and cancel on timeout',bus=True)
    s.add_argument('name')
    s.add_argument('--inputs')
    return p


def _token():
    token=os.environ.get('NFUNC_TOKEN')
    if not token:
        raise ValueError('Set a private NFUNC_TOKEN for this broker and its clients')
    return token


def _port(a):
    return int(os.environ.get('NFUNC_PORT','7456')) if a.port is None else a.port


def _main(a,stack):
    op=a.op
    if op=='plugins':
        return emit(plugins.available())
    if op=='broker':
        b=stack.enter_context(Broker(port=_port(a),token=_token()))
        emit({'port':b.port})
        return b.serve_forever()
    if op=='launch':
        client,b,children=stack.enter_context(launch(read(a.manifest),models=a.models,plugins=a.plugin,
            timeout=a.timeout,allowed_effects=a.allow,port=(_port(a) if not a.run or a.port else 0),
            token=_token() if not a.run else None))
        if a.run:
            reg=Registry(allowed_effects=a.allow)
            connect(client,reg,timeout=a.timeout)
            plan=compile_program(read(a.run),reg)
            return emit(plan.run(**read(a.inputs)),a.out)
        emit({'port':b.port,'nodes':client.list_nodes()})
        while all(c.poll() is None for c in children):
            time.sleep(.25)
        raise RuntimeError('Provider exited unexpectedly')
    n=None
    if op in ('graph','serve','publish','echo','record','replay','action','host','stream') or getattr(a,'remote',False):
        n=stack.enter_context(Node(a.name if op in ('serve','stream','host') else 'cli_'+secrets.token_hex(6),
                                   port=_port(a),token=_token(),timeout=a.timeout))
    if op=='graph':
        return emit(n.status())
    if op=='publish':
        return n.publish(a.topic,read(a.file))
    if op=='echo':
        sub=n.subscribe(a.topic)
        for _ in range(a.count):
            emit(sub.get(timeout=a.timeout))
        return
    if op=='record':
        with n.record(a.file,a.topics):
            time.sleep(a.seconds)
        return
    if op=='replay':
        return n.replay(a.file,speed=a.speed)
    if op=='action':
        goal=n.start_action(a.name,read(a.inputs),timeout=a.timeout)
        try:
            return emit(goal.result(timeout=a.timeout))
        except (KeyboardInterrupt,TimeoutError):
            goal.cancel()
            raise
    reg=Registry(allowed_effects=a.allow)
    if a.models:
        from .models import register
        reg.install(register)
    for plugin in a.plugin:
        plugins.load(reg,plugin)
    if getattr(a,'remote',False):
        connect(n,reg,timeout=a.timeout)
    if op in ('host','stream'):
        from .pipeline import stream,serve_plan,batch_action
        plan=compile_program(read(a.program),reg)
        if op=='host':
            spec=serve_plan(n,plan,a.function,provider=a.name)
            batch_action(n,plan,'/batch/'+a.function)
            emit(spec.to_dict())
            return n.serve_forever()
        return emit(stream(n,plan,a.source,a.target,count=a.count,maxsize=a.queue,
                           ready=lambda:emit({'subscribed':a.source})))
    if op=='catalog':
        return emit(reg.catalog(),a.out)
    if op=='serve':
        names=expose(n,reg,names=a.select)
        if not names:
            raise ValueError('No available functions')
        n.serve('/nfunc-launch/1/ready/'+a.name,lambda:dict(ready=True),spec={'count':len(names)})
        if not a.quiet:
            emit([s.key for s in names])
        return n.serve_forever()
    if op=='call':
        return emit(reg.call(a.target,read(a.inputs),provider=a.provider,version=a.function_version),a.out)
    if op=='check':
        doc=read(a.file)
        if doc.get('format')=='nfunc.launch/1':
            validate_launch(doc)
        elif doc.get('format')=='nfunc.catalog/1':
            if set(doc)!={'format','functions'} or not isinstance(doc['functions'],list):
                raise ValueError('Malformed catalog')
            entries=[FunctionSpec.from_dict(s) for s in doc['functions']]
            if len(set(s.key for s in entries))!=len(entries):
                raise ValueError('Duplicate catalog entries')
        elif 'nodes' in doc:
            compile_program(doc,reg)
        else:
            FunctionSpec.from_dict(doc)
        return emit({'valid':True})
    if op=='compile':
        return emit(compile_program(read(a.program),reg).to_dict(),a.out)
    if op=='run':
        return emit(compile_program(read(a.target),reg).run(**read(a.inputs)),a.out)


def main(argv=None):
    args=_parser().parse_args(argv)
    try:
        with ExitStack() as stack:
            _main(args,stack)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f'nfunc: {type(exc).__name__}: {exc}',file=sys.stderr)
        return 2
