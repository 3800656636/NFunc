"""Version 1 framing for local, mutually authenticated peers. Only data is transported."""
import base64
import hashlib
import hmac
import json
import math
import re
import socket
import struct
import secrets

import numpy as np


HOST = "127.0.0.1"
MAX_FRAME = 16 << 20
MAX_ARRAY = 8 << 20
_ARRAY = "$nfunc.array"
_DTYPES = {np.dtype(name).newbyteorder(order).str for name in
           ("?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8",
            "f2", "f4", "f8", "c8", "c16") for order in ("<", ">")}


class BusError(RuntimeError):
    """Network, protocol or lookup failure."""


class BusClosed(BusError):
    """No more data can be received."""


class RemoteError(BusError):
    """A remote handler reported failure."""


def name(value):
    if not isinstance(value, str) or not 0 < len(value) <= 256 or not value.isprintable() or not value.strip():
        raise ValueError("Expected a printable name of 1 to 256 characters")
    return value


def _pack(x):
    if isinstance(x, np.ndarray):
        if x.dtype.str not in _DTYPES or x.nbytes > MAX_ARRAY or x.ndim > 32 or any(d > MAX_ARRAY for d in x.shape):
            raise ValueError("Unsupported array size or dtype")
        return {_ARRAY: x.dtype.str, "shape": list(x.shape),
                "data": base64.b64encode(x.tobytes(order="C")).decode("ascii")}
    if isinstance(x, np.generic):
        if x.dtype.str not in _DTYPES or x.dtype.kind == "c":
            raise ValueError("Use an ndarray for complex values")
        return x.item()
    if isinstance(x, dict):
        if _ARRAY in x or not all(isinstance(k, str) for k in x):
            raise ValueError("Dictionary keys must be strings other than "+_ARRAY)
        return {k:_pack(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)):
        return [_pack(v) for v in x]
    return x


def _unpack(x):
    if isinstance(x, dict) and _ARRAY in x:
        dtype, shape, data = x[_ARRAY], x.get("shape"), x.get("data")
        if (len(x)!=3 or not isinstance(dtype,str) or dtype not in _DTYPES or
                not isinstance(shape,list) or len(shape)>32 or not isinstance(data,str) or
                any(type(d)!=int or not 0<=d<=MAX_ARRAY for d in shape)):
            raise ValueError("Invalid array header")
        size = math.prod(shape)*np.dtype(dtype).itemsize
        if size > MAX_ARRAY or len(data)!=4*((size+2)//3):
            raise ValueError("Invalid array size")
        buf = base64.b64decode(data, validate=True)
        if len(buf)!=size:
            raise ValueError("Invalid array body")
        return np.frombuffer(buf,dtype=dtype).reshape(shape).copy()
    if isinstance(x,dict):
        return {k:_unpack(v) for k,v in x.items()}
    if isinstance(x,list):
        return [_unpack(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x):
        raise ValueError("Nonfinite scalar")
    return x


def encode(x):
    packet=json.dumps(_pack(x),allow_nan=False,separators=(",",":"),ensure_ascii=False).encode("utf8")
    if len(packet)>MAX_FRAME:
        raise ValueError("Frame exceeds 16 MiB")
    return packet


def decode(packet):
    if len(packet)>MAX_FRAME:
        raise ValueError("Oversized frame")
    obj = _unpack(json.loads(packet))
    if not isinstance(obj,dict):
        raise ValueError("Message must be a record")
    return obj


def frame(msg):
    payload=encode(msg)
    return struct.pack("!I",len(payload))+payload


def _recv(sock,n):
    buf=bytearray(n)
    view=memoryview(buf)
    while view:
        received=sock.recv_into(view)
        if not received:
            raise BusClosed("Disconnected")
        view=view[received:]
    return buf


def read(sock,limit=MAX_FRAME):
    n,=struct.unpack("!I",_recv(sock,4))
    if not 0<n<=limit:
        raise ValueError("Invalid length")
    return decode(_recv(sock,n))


def shutdown(sock):
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    sock.close()


def _nonce(value):
    if not isinstance(value,str) or not re.fullmatch("[a-f0-9]{64}",value):
        raise BusError("Invalid handshake")
    return value


def _proof(token,role,node,left,right):
    if not isinstance(token,str) or not token:
        raise ValueError("A nonempty private token is required")
    body=encode({"v":1,"role":role,"name":node,"left":left,"right":right})
    return hmac.new(token.encode("utf8"),body,hashlib.sha256).hexdigest()


def accept(sock,token):
    left=secrets.token_hex(32)
    sock.sendall(frame({"left":left}))
    msg=read(sock,4096)
    node=name(msg.get("node"))
    right=_nonce(msg.get("right"))
    if not hmac.compare_digest(_proof(token,"client",node,left,right),msg.get("proof","")):
        sock.sendall(frame({"error":"Authentication failed"}))
        raise BusError("Authentication failed")
    return node,frame({"proof":_proof(token,"broker",node,left,right)})


def connect(sock,node,token):
    left=_nonce(read(sock,4096).get("left"))
    right=secrets.token_hex(32)
    sock.sendall(frame({"node":node,"right":right,"proof":_proof(token,"client",node,left,right)}))
    msg=read(sock,4096)
    if "error" in msg:
        raise BusError(str(msg["error"]))
    if not hmac.compare_digest(_proof(token,"broker",node,left,right),msg.get("proof","")):
        raise BusError("Broker authentication failed")
