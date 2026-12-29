"""Local NFunc node with reply routing, bounded subscriptions and cancellable actions."""
from collections import deque
from concurrent.futures import Future, CancelledError, TimeoutError as WaitTimeout
from contextlib import contextmanager
from copy import deepcopy
import queue
import secrets
import socket
import threading
import time

from . import _wire as wire
from ._broker import thread
from ._wire import BusClosed, BusError, RemoteError


class Subscription:
    """FIFO of recent events; oldest items are discarded on overflow."""
    def __init__(self,maxsize=64):
        if type(maxsize)!=int or maxsize<=0:
            raise ValueError("maxsize must be positive")
        self._items=deque(maxlen=maxsize)
        self._changed=threading.Condition()
        self._closed=False
        self.dropped=0
        self._cleanup=None

    def _put(self,value):
        with self._changed:
            if not self._closed:
                if len(self._items)==self._items.maxlen:
                    self.dropped+=1
                self._items.append(value)
                self._changed.notify()

    def get(self,timeout=None):
        with self._changed:
            if not self._changed.wait_for(lambda: self._items or self._closed,timeout):
                raise queue.Empty
            if self._items:
                return self._items.popleft()
            raise BusClosed("Subscription closed")

    def _end(self):
        with self._changed:
            self._closed=True
            self._changed.notify_all()

    def close(self):
        try:
            if self._cleanup is not None:
                self._cleanup()
        finally:
            self._end()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()


class Goal:
    """An accepted action. Waiting with a deadline does not implicitly cancel the action."""
    def __init__(self,node,identifier):
        self._node=node
        self._id=identifier
        self._result=Future()
        self._ack=Future()
        self.feedback=Subscription()

    def result(self,timeout=None):
        try:
            return self._result.result(timeout)
        except WaitTimeout as exc:
            raise TimeoutError("Action result timed out") from exc

    def done(self):
        return self._result.done()

    def cancelled(self):
        return self._result.cancelled()

    def cancel(self,timeout=10):
        return False if self.done() else self._node._req("cancel",timeout,target=self._id)


class ActionContext:
    def __init__(self,node,ticket):
        self._node=node
        self._ticket=ticket
        self._stopped=threading.Event()

    @property
    def cancelled(self):
        return self._stopped.is_set()

    def check_cancelled(self):
        if self.cancelled:
            raise CancelledError()

    def feedback(self,value):
        self.check_cancelled()
        self._node._send(op="feedback",ticket=self._ticket,value=value)


class Node:
    """A named bidirectional client of a Broker on this machine."""
    def __init__(self,name,*,port,token,timeout=5,workers=16):
        self.name=wire.name(name)
        if not isinstance(workers,int) or workers<1:
            raise ValueError("workers must be positive")
        self._workers=threading.BoundedSemaphore(workers)
        self._lock=threading.RLock()
        self._write=threading.Lock()
        self._change=threading.RLock()
        self._closed=threading.Event()
        self._requests={}
        self._listeners={}
        self._handlers={}
        self._active={}
        sock=self._sock=socket.socket()
        try:
            sock.settimeout(timeout)
            sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            sock.connect((wire.HOST,port))
            wire.connect(sock,self.name,token)
            sock.settimeout(None)
        except OSError as exc:
            wire.shutdown(sock)
            raise BusError("Cannot connect to local broker") from exc
        except Exception:
            wire.shutdown(sock)
            raise
        self._reader=thread(self._listen)

    @property
    def closed(self):
        return self._closed.is_set()

    def _send(self,**msg):
        if self.closed:
            raise BusClosed("Node is closed")
        packet=wire.frame(msg)
        try:
            with self._write:
                self._sock.sendall(packet)
        except OSError as exc:
            self._end()
            raise BusClosed("Disconnected") from exc

    def _req(self,op,timeout=10,**params):
        key=secrets.token_hex(16)
        goal=Goal(self,key) if params.get("type")=="action" and op=="invoke" else None
        result=goal._result if goal else Future()
        with self._lock:
            if self.closed:
                raise BusClosed("Node is closed")
            self._requests[key]=(result,goal)
        try:
            self._send(op=op,id=key,**params)
            if goal is not None:
                goal._ack.result(timeout)
                return goal
            return result.result(timeout)
        except WaitTimeout as exc:
            if op=="invoke":
                try:
                    self._send(op="cancel",id=secrets.token_hex(16),target=key)
                except BusClosed:
                    pass
            raise TimeoutError(op+" timed out") from exc
        except Exception:
            with self._lock:
                self._requests.pop(key,None)
            raise
        finally:
            if goal is None or not goal._ack.done():
                with self._lock:
                    self._requests.pop(key,None)

    def _listen(self):
        try:
            while not self.closed:
                msg=wire.read(self._sock)
                kind=msg["kind"]
                if kind=="run":
                    self._run(msg)
                    continue
                with self._lock:
                    if kind=="event":
                        listeners=self._listeners.get(msg["topic"],())
                        for i,fn in enumerate(listeners):
                            # A subscriber may mutate its array without affecting other readers.
                            fn(msg["value"] if i==len(listeners)-1 else deepcopy(msg["value"]))
                    elif kind=="abort":
                        ctx=self._active.get(msg["ticket"])
                        if ctx:
                            ctx._stopped.set()
                    elif kind in ("feedback","accepted","reply"):
                        key=msg["id"]
                        if key not in self._requests:
                            continue
                        result,goal=self._requests[key]
                        if kind=="feedback":
                            if goal:
                                goal.feedback._put(msg["value"])
                        elif kind=="accepted":
                            goal._ack.set_result(True)
                        else:
                            del self._requests[key]
                            if "error" in msg:
                                result.set_exception(BusError(msg["error"]))
                            elif msg.get("remote") is not None:
                                result.set_exception(RemoteError(msg["remote"]))
                            elif msg.get("cancelled"):
                                result.cancel()
                            else:
                                result.set_result(msg["value"])
                            if goal:
                                if not goal._ack.done():
                                    goal._ack.set_exception(result.exception() or BusError("Rejected"))
                                goal.feedback._end()
        except (OSError,BusError,TypeError,ValueError,KeyError,RecursionError,OverflowError):
            pass
        finally:
            self._end()

    def _run(self,msg):
        ticket=msg["ticket"]
        with self._lock:
            handler=self._handlers.get((msg["type"],msg["name"]))
            if handler is not None and self._workers.acquire(blocking=False):
                ctx=ActionContext(self,ticket)
                self._active[ticket]=ctx
                thread(self._execute,ctx,handler,msg)
                return
        self._send(op="complete",ticket=ticket,error="Handler unavailable or busy")

    def _execute(self,ctx,handler,msg):
        ticket=msg["ticket"]
        try:
            ctx.check_cancelled()
            args=(ctx,) if msg["type"]=="action" else ()
            result=handler(*args,**msg["inputs"])
            if not isinstance(result,dict):
                raise TypeError("Handler must return a dict")
            ctx.check_cancelled()
            self._send(op="complete",ticket=ticket,value=result)
        except Exception as exc:
            if not ctx.cancelled:
                try:
                    self._send(op="complete",ticket=ticket,error=(type(exc).__name__+": "+str(exc))[:1024])
                except BusError:
                    pass
        finally:
            with self._lock:
                self._active.pop(ticket,None)
                self._workers.release()

    def list_nodes(self):
        return self._req("nodes")

    def list_services(self):
        return self._req("list",type="service")

    def list_actions(self):
        return self._req("list",type="action")

    def wait_for_service(self,name,timeout=10,*,kind="service"):
        """Wait for service or action discovery, returning its advertised specification."""
        wire.name(name)
        if kind not in ("service","action"):
            raise ValueError("Expected service or action")
        if not 0 < timeout < float("inf"):
            raise ValueError("Expected a finite positive timeout")
        until=time.monotonic()+timeout
        while (left:=until-time.monotonic())>0:
            catalog=self._req("list",left,type=kind)
            if name in catalog:
                return catalog[name]
            if self._closed.wait(max(0,min(.05,until-time.monotonic()))):
                raise BusClosed("Node is closed")
        raise TimeoutError(kind+" did not appear: "+name)

    def status(self):
        return self._req("status")

    def _register(self,kind,name,handler,spec):
        if not callable(handler):
            raise TypeError("Handler must be callable")
        key=(kind,wire.name(name))
        with self._change:
            with self._lock:
                if key in self._handlers:
                    raise BusError("Already registered: "+name)
                self._handlers[key]=handler
            try:
                self._req("register",type=kind,name=name,spec={} if spec is None else spec)
            except Exception:
                with self._lock:
                    self._handlers.pop(key,None)
                raise

    def serve(self,name,handler,spec=None):
        self._register("service",name,handler,spec)

    def action(self,name,handler,spec=None):
        self._register("action",name,handler,spec)

    def unregister(self,name,kind="service"):
        with self._change:
            self._req("unregister",type=kind,name=name)
            with self._lock:
                self._handlers.pop((kind,name),None)

    def call(self,name,inputs,timeout=10):
        return self._req("invoke",timeout,type="service",name=name,inputs=inputs)

    def start_action(self,name,inputs,timeout=10):
        return self._req("invoke",timeout,type="action",name=name,inputs=inputs)

    def publish(self,topic,value):
        return self._req("publish",topic=topic,value=value)

    def _attach(self,topic,fn,sub):
        wire.name(topic)
        with self._change:
            with self._lock:
                listeners=self._listeners.setdefault(topic,{})
                listeners[fn]=sub
            if len(listeners)==1:
                try:
                    self._req("subscribe",topic=topic)
                except Exception:
                    with self._lock:
                        self._listeners.pop(topic,None)
                    raise

    def _detach(self,topic,fn):
        with self._change:
            with self._lock:
                listeners=self._listeners.get(topic,{})
                if fn not in listeners:
                    return
            if len(listeners)==1 and not self.closed:
                self._req("unsubscribe",topic=topic)
            with self._lock:
                listeners.pop(fn,None)
                if not listeners:
                    self._listeners.pop(topic,None)

    def subscribe(self,topic,maxsize=64):
        sub=Subscription(maxsize)
        self._attach(topic,sub._put,sub)
        sub._cleanup=lambda:self._detach(topic,sub._put)
        return sub

    @contextmanager
    def record(self,path,topics,maxsize=256):
        """Create a new JSONL file, preserving arrival order. Never overwrite a file."""
        names=list(dict.fromkeys([topics] if isinstance(topics,str) else topics))
        if not names:
            raise ValueError("Expected at least one topic")
        sub=Subscription(maxsize)
        start=time.monotonic_ns()
        attached={}
        errors=[]
        with open(path,"xb") as stream:
            def write():
                try:
                    while True:
                        stream.write(wire.encode(sub.get())+b"\n")
                except BusClosed:
                    pass
                except Exception as exc:
                    errors.append(exc)
            writer=thread(write)
            try:
                for topic in names:
                    def push(value,key=topic):
                        sub._put(dict(t_ns=time.monotonic_ns()-start,topic=key,value=value))
                    self._attach(topic,push,sub)
                    attached[topic]=push
                yield
            finally:
                try:
                    for topic,fn in attached.items():
                        self._detach(topic,fn)
                finally:
                    sub._end()
                    writer.join()
            if errors:
                raise BusError("Recording failed") from errors[0]
            if sub.dropped:
                raise BusError("Recording lost %d events"%sub.dropped)

    def replay(self,path,speed=0):
        if not 0<=speed<float("inf"):
            raise ValueError("Invalid replay speed")
        start=time.monotonic()
        prior=0
        count=0
        with open(path,"rb") as stream:
            while line:=stream.readline(wire.MAX_FRAME+2):
                item=wire.decode(line.rstrip(b"\n"))
                t=item["t_ns"]
                if type(t)!=int or t<prior:
                    raise ValueError("Invalid timestamp")
                prior=t
                if speed>0:
                    delay=start+t/1e9/speed-time.monotonic()
                    if delay>0 and self._closed.wait(delay):
                        raise BusClosed("Node is closed")
                self.publish(wire.name(item["topic"]),item["value"])
                count+=1
        return count

    def _end(self):
        with self._lock:
            if self.closed:
                return
            self._closed.set()
            wire.shutdown(self._sock)
            for ctx in self._active.values():
                ctx._stopped.set()
            for group in self._listeners.values():
                for sub in group.values():
                    sub._end()
            self._listeners.clear()
            for result,goal in self._requests.values():
                result.set_exception(BusClosed("Disconnected"))
                if goal:
                    if not goal._ack.done():
                        goal._ack.set_exception(BusClosed("Disconnected"))
                    goal.feedback._end()
            self._requests.clear()

    def close(self):
        if not self.closed:
            try:
                self._req("bye",1)
            except (BusClosed,TimeoutError):
                pass
            self._end()
        if self._reader is not threading.current_thread():
            self._reader.join(1)

    def serve_forever(self):
        while not self._closed.wait(.25):
            pass

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
