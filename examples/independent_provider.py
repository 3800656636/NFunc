"""Example implementation of one NFunc operation, without importing the SDK.

Input model: tip_B.npz from the frozen research demo. Only NumPy is required.
Run on its own loopback broker. Do not register another B provider on that broker.
"""
import base64, hashlib, hmac, io, json, os, re, secrets, socket, struct, sys
from pathlib import Path
import numpy as np

SPEC = {
    "abi":"nfunc.function/1", "name":"hinge.will_tip", "provider":"B", "version":"1.0.0",
    "inputs":{
        "body":{"dtype":"float64","shape":["B",6],"unit":"","semantic":"hinge.body.v1"},
        "force":{"dtype":"float64","shape":["B"],"unit":"N","semantic":"hinge.force"}
    },
    "outputs":{"tip":{"dtype":"bool","shape":["B"],"unit":"","semantic":"hinge.tip"}},
    "effects":[], "description":"Standalone numerical implementation for simulated bodies"
}
NODE = 'lab.independent'
LIMIT = 16 << 20


def encode(x,sort=False):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'),sort_keys=sort).encode()


def identity():
    doc={k:v for k,v in SPEC.items() if k not in ('description','provider')}
    fingerprint=hashlib.sha256(encode(doc,True)).hexdigest()
    key=[SPEC[k] for k in ('name','provider','version')]+[fingerprint]
    return fingerprint, '/nfunc/1/'+hashlib.sha256(encode(key)).hexdigest()


def receive(stream):
    head=stream.read(4)
    if len(head)!=4:
        raise EOFError()
    size,=struct.unpack('!I',head)
    if not 0<size<=LIMIT:
        raise ValueError('Bad frame size')
    data=stream.read(size)
    if len(data)!=size:
        raise EOFError()
    return json.loads(data)


def send(sock,obj):
    blob=encode(obj)
    if len(blob)>LIMIT:
        raise ValueError('Output too large')
    sock.sendall(struct.pack('!I',len(blob))+blob)


def handshake(sock,stream):
    left=receive(stream)['left']
    if not re.fullmatch('[0-9a-f]{64}',left):
        raise ValueError('Invalid challenge')
    right=secrets.token_hex(32)
    def sign(role):
        message=encode(dict(v=1,role=role,name=NODE,left=left,right=right))
        return hmac.new(os.environ['NFUNC_TOKEN'].encode(),message,hashlib.sha256).hexdigest()
    send(sock,dict(node=NODE,right=right,proof=sign('client')))
    if not hmac.compare_digest(receive(stream).get('proof',''),sign('broker')):
        raise RuntimeError('Broker authentication failed')


def tensor(value,width=None):
    if isinstance(value,dict):
        if set(value)!={'$nfunc.array','shape','data'} or value['$nfunc.array']!='<f8':
            raise ValueError('Expected a little-endian float64 tensor')
        shape=value['shape']
        if not isinstance(shape,list) or len(shape)!=(2 if width else 1) or any(type(d)!=int or not 0<=d<=1048576 for d in shape):
            raise ValueError('Invalid shape')
        raw=base64.b64decode(value['data'],validate=True)
        if len(raw)>8<<20:
            raise ValueError('Oversized input')
        x=np.frombuffer(raw,dtype='<f8').reshape(shape)
    else:
        def numeric(obj):
            return all(numeric(v) for v in obj) if isinstance(obj,list) else type(obj) in (int,float)
        if not numeric(value):
            raise ValueError('Not numeric')
        x=np.asarray(value,dtype=np.float64)
    if (x.ndim!=(2 if width else 1) or (width and x.shape[1]!=width) or
            not np.isfinite(x).all() or x.nbytes>8<<20):
        raise ValueError('Bad input dimensions or values')
    return x


def predict(weights, body, force):
    body=tensor(body,6)
    force=tensor(force)
    if len(body)!=len(force):
        raise ValueError('Batch dimensions differ')
    m,h,w,a,b,t=body.T
    tick=np.rint(t/.005)
    valid=((.4<=m)&(m<=2)&(.12<=h)&(h<=.47)&(.25*h<=w)&(w<=.85*h)&
           (.50<=a)&(a<=.98)&(.1<=b)&(b<=3)&(10<=tick)&(tick<=45)&
           (np.abs(t/.005-tick)<1e-5)&(0<=force)&(force<=6*9.81*m+1e-9))
    if not valid.all():
        raise ValueError('Outside the hinge demo domain')
    z=np.log(np.column_stack((body,force))+.001)
    z=((z-weights['mu'])/weights['sd']).astype('float32')
    for i in range(4):
        z=z@weights['w'+str(i)]+weights['b'+str(i)]
        z=z/(1+np.exp(-z)) if i<3 else np.tanh(z)
    y=(z[:,0]-weights['threshold'])*weights['sign']>0
    return {'tip':{'$nfunc.array':'|b1','shape':[len(y)],'data':base64.b64encode(y.tobytes()).decode()}}


def main(path):
    data=Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest()!='1dab8300e239a884b68aac866901a73d0ecaf5fda888e923a39ad148e8e7a776':
        raise ValueError('Expected the original tip_B.npz fixture')
    with np.load(io.BytesIO(data),allow_pickle=False) as f:
        weights=dict(f)
    _,address=identity()
    with socket.create_connection(('127.0.0.1',int(os.environ['NFUNC_PORT'])),timeout=5) as sock, sock.makefile('rb') as stream:
        handshake(sock,stream)
        send(sock,dict(op='register',id='registration',type='service',name=address,spec=SPEC))
        reply=receive(stream)
        if reply.get('id')!='registration' or reply.get('value') is not True:
            raise RuntimeError(reply.get('error','Registration failed'))
        sock.settimeout(None)
        print('ready',address,flush=True)
        while True:
            try:
                msg=receive(stream)
            except EOFError:
                return
            if msg.get('kind')!='run':
                continue
            response=dict(op='complete',ticket=msg['ticket'])
            try:
                if msg['name']!=address or set(msg['inputs'])!={'body','force'}:
                    raise ValueError('Unexpected function or ports')
                response['value']=predict(weights,**msg['inputs'])
            except (KeyError,TypeError,ValueError,OverflowError):
                response['error']='Invalid hinge input'
            send(sock,response)


if __name__=='__main__':
    main(sys.argv[1])
