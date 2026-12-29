"""Single-process broker. Dispatch is serialized; socket writes never hold the routing lock."""
import queue
import secrets
import socket
import threading

from . import _wire as wire
from ._wire import BusError


def thread(fn,*args):
    task=threading.Thread(target=fn,args=args,daemon=True,name="nf-"+fn.__name__)
    task.start()
    return task


class _Link:
    """Bounded outgoing queue. Terminate a stuck receiver rather than losing RPC replies."""
    def __init__(self,sock):
        self.sock=sock
        self.out=queue.Queue(256)
        self.size=0
        self.lock=threading.Lock()
        self.active=True
        self.topics=set()
        self.name=None

    def post(self, packet):
        with self.lock:
            if not self.active:
                return
            if self.size+len(packet)<=64<<20 and not self.out.full():
                self.out.put_nowait(packet)
                self.size+=len(packet)
                return
        self.close()

    def send(self,**msg):
        self.post(wire.frame(msg))

    def write(self):
        try:
            while self.active:
                packet=self.out.get()
                if packet is None:
                    break
                self.sock.sendall(packet)
                with self.lock:
                    self.size-=len(packet)
        except OSError:
            self.close()

    def close(self):
        with self.lock:
            if self.active:
                self.active=False
                if not self.out.full():
                    self.out.put_nowait(None)
                wire.shutdown(self.sock)


class Broker:
    """Loopback-only broker; construction starts listening immediately."""
    def __init__(self,port=0,token=None):
        self.token=secrets.token_urlsafe(32) if token is None else token
        if not isinstance(self.token,str) or not self.token:
            raise ValueError("Nonempty token required")
        self._lock=threading.RLock()
        self._stopped=threading.Event()
        self._links=set()
        self._nodes={}
        self._catalog={"service":{},"action":{}}
        self._calls={}
        self._listener=socket.socket()
        try:
            self._listener.bind((wire.HOST,port))
            self.port=self._listener.getsockname()[1]
            self._listener.listen(64)
            self._listener.settimeout(.25)
        except Exception:
            self._listener.close()
            raise
        self._task=thread(self._listen)

    def _listen(self):
        while not self._stopped.is_set():
            try:
                sock,_=self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            link=_Link(sock)
            with self._lock:
                if self._stopped.is_set() or len(self._links)>=128:
                    link.close()
                    continue
                self._links.add(link)
            thread(self._serve,link)

    def _serve(self, link):
        sock=link.sock
        try:
            sock.settimeout(4)
            sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            link.name,proof=wire.accept(sock,self.token)
            with self._lock:
                if link.name in self._nodes:
                    sock.sendall(wire.frame({"error":"Duplicate node: "+link.name}))
                    return
                self._nodes[link.name]=link
            sock.sendall(proof)
            sock.settimeout(None)
            thread(link.write)
            while link.active:
                msg=wire.read(sock)
                with self._lock:
                    if msg.get("op")=="bye":
                        # Detach before acknowledgement, making immediate name reuse deterministic.
                        self._forget(link)
                        link.send(kind="reply",id=msg["id"],value=True)
                        break
                    try:
                        self._dispatch(link,msg)
                    except (TypeError,ValueError,KeyError,BusError) as exc:
                        link.send(kind="reply",id=msg.get("id"),error=str(exc)[:1024])
            if link.active:
                # Stay alive until the client consumes the final acknowledgement or disconnects.
                sock.settimeout(1)
                sock.recv(1)
        except (OSError,TypeError,ValueError,KeyError,BusError,RecursionError,OverflowError):
            pass
        finally:
            with self._lock:
                self._forget(link)
                self._links.discard(link)
            link.close()

    def _forget(self,peer):
        if self._nodes.get(peer.name) is not peer:
            return
        del self._nodes[peer.name]
        for entries in self._catalog.values():
            for key,(owner,_) in list(entries.items()):
                if owner is peer:
                    del entries[key]
        for ticket,(client,provider,req,_) in list(self._calls.items()):
            if peer is provider or peer is client:
                del self._calls[ticket]
                if peer is client:
                    provider.send(kind="abort",ticket=ticket)
                else:
                    client.send(kind="reply",id=req,error="Provider disconnected: "+peer.name)

    def _dispatch(self,peer,msg):
        op=msg["op"]
        if op in ("complete","feedback"):
            ticket=msg["ticket"]
            entry=self._calls.get(ticket)
            if not entry or entry[1] is not peer:
                return
            client,_,req,kind=entry
            if op=="feedback":
                if kind=="action":
                    client.send(kind="feedback",id=req,value=msg["value"])
            else:
                client.send(kind="reply",id=req,value=msg.get("value"),remote=msg.get("error"))
                del self._calls[ticket]
            return
        req=wire.name(msg["id"])
        result=True
        if op=="nodes":
            result=sorted(self._nodes)
        elif op=="list":
            result={n:spec for n,(_,spec) in self._catalog[msg["type"]].items()}
        elif op=="status":
            result=dict(nodes=sorted(self._nodes),inflight=len(self._calls),
                        services={k:v[0].name for k,v in self._catalog["service"].items()},
                        actions={k:v[0].name for k,v in self._catalog["action"].items()},
                        topics={k:sorted(p.name for p in self._nodes.values() if k in p.topics)
                                for k in set().union(*(p.topics for p in self._nodes.values()))})
        elif op in ("register","unregister"):
            key=wire.name(msg["name"])
            table=self._catalog[msg["type"]]
            if op=="register":
                if key in table:
                    raise BusError("Already registered: "+key)
                if not isinstance(msg["spec"],dict):
                    raise TypeError("Spec must be a dict")
                if len(wire.encode(msg["spec"]))>65536:
                    raise ValueError("Spec too large")
                table[key]=(peer,msg["spec"])
            else:
                if key not in table or table[key][0] is not peer:
                    raise BusError("Not owner: "+key)
                del table[key]
        elif op in ("subscribe","unsubscribe"):
            topic=wire.name(msg["topic"])
            if op=="subscribe":
                peer.topics.add(topic)
            else:
                peer.topics.discard(topic)
        elif op=="publish":
            topic=wire.name(msg["topic"])
            packet=wire.frame(dict(kind="event",topic=topic,value=msg["value"]))
            targets=[p for p in self._nodes.values() if topic in p.topics]
            for p in targets:
                p.post(packet)
            result=len(targets)
        elif op=="invoke":
            key=wire.name(msg["name"])
            kind=msg["type"]
            table=self._catalog[kind]
            if key not in table:
                raise BusError("Unknown "+kind+": "+key)
            if not isinstance(msg["inputs"],dict):
                raise TypeError("Inputs must be a dict")
            provider=table[key][0]
            ticket=secrets.token_hex(16)
            provider.send(kind="run",name=key,type=kind,ticket=ticket,inputs=msg["inputs"])
            self._calls[ticket]=(peer,provider,req,kind)
            if kind=="action":
                peer.send(kind="accepted",id=req)
            return
        elif op=="cancel":
            result=False
            for ticket,(client,provider,key,_) in list(self._calls.items()):
                if client is peer and key==msg["target"]:
                    del self._calls[ticket]
                    provider.send(kind="abort",ticket=ticket)
                    peer.send(kind="reply",id=key,cancelled=True)
                    result=True
                    break
        else:
            raise BusError("Invalid operation")
        peer.send(kind="reply",id=req,value=result)

    def close(self):
        with self._lock:
            if self._stopped.is_set():
                return
            self._stopped.set()
            self._listener.close()
            for peer in list(self._links):
                peer.close()
        self._task.join(1)

    def serve_forever(self):
        while not self._stopped.wait(.25):
            pass

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
