import concurrent.futures as futures
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import numpy as np

from nfunc.bus import (Broker, BusClosed, BusError, CancelledError, Node, RemoteError)
from nfunc.bus import _wire


CHILD = r"""
import os
import time
import numpy as np
from nfunc.bus import Node

def action(ctx, count):
    for i in range(count):
        ctx.check_cancelled()
        ctx.feedback(i)
        time.sleep(.005)
    return {'total':count}

with Node('child', port=int(os.environ['NF_PORT']), token=os.environ['NF_TOKEN']) as server:
    server.serve('test/square', lambda x: {'value': np.square(x)}, spec={'unit':'m2'})
    server.serve('wait', lambda: (time.sleep(15), {})[-1])
    server.action('run', action, spec={'unit':'tick'})
    server.serve('announce', lambda: {'receivers': server.publish('/signal', np.arange(3))})
    server.serve_forever()
"""


def wait_for(ready,timeout=5):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if ready():
            return
        time.sleep(.01)
    raise AssertionError("Condition was not reached")


class TestBus(unittest.TestCase):
    def setUp(self):
        self.b=Broker()
        self.addCleanup(self.b.close)
        self.conn=dict(port=self.b.port,token=self.b.token)
        self.c=self.node("reader")

    def node(self,name,**kwargs):
        n=Node(name,**self.conn,**kwargs)
        self.addCleanup(n.close)
        return n

    def test_auth_names_and_reuse(self):
        with self.assertRaises(BusError):
            Node("invalid",port=self.b.port,token="wrong")
        with self.assertRaises(BusError):
            self.node("reader")
        with self.assertRaises(ValueError):
            self.node("")
        n=self.node("model.图像")
        n.serve("/camera.read",lambda:{},spec={"tag":"v.0"})
        with self.assertRaises(BusError):
            self.c.serve("/camera.read",lambda:{})
        self.assertEqual(self.c.list_nodes(),["model.图像","reader"])
        self.assertEqual(self.c.list_services(),{"/camera.read":{"tag":"v.0"}})
        self.assertEqual(self.c.wait_for_service("/camera.read"),{"tag":"v.0"})
        with self.assertRaises(TimeoutError):
            self.c.wait_for_service("not_available",timeout=.05)
        n.unregister("/camera.read")
        self.assertFalse(self.c.list_services())
        n.close()
        self.assertEqual(self.c.list_nodes(),["reader"])
        self.node("model.图像")
        with self.assertRaises(BusError):
            self.c.call("missing",{},timeout=.5)
        with self.assertRaises(BusError):
            self.c.start_action("missing",{},timeout=.5)

    def test_local_service_calls_and_validation(self):
        self.c.serve("echo",lambda x:{"copy":x})
        self.c.serve("nested",lambda x:self.c.call("echo",dict(x=x)))
        for value in (np.array(5,dtype="i8"),np.ones((0,3),dtype="f4"),
                      np.arange(120).reshape(12,10)[:,::2],np.array([2j],dtype="c8")):
            out=self.c.call("nested",{"x":value},timeout=1)["copy"]
            np.testing.assert_array_equal(out,value)
            self.assertEqual(out.dtype,value.dtype)
        with self.assertRaises(ValueError):
            self.c.call("echo",{"x":np.array([None],dtype=object)})
        with self.assertRaises(ValueError):
            self.c.call("echo",{"x":float("nan")})
        with self.assertRaises(ValueError):
            self.c.publish("/events",{"$nfunc.array":"i8"})
        with self.assertRaises(RemoteError):
            self.c.call("echo",{"bad":1})
        self.c.serve("broken",lambda:1)
        with self.assertRaises(RemoteError):
            self.c.call("broken",{})
        self.assertEqual(self.c.status()["inflight"],0)

    def test_concurrent_call_timeout_and_cleanup(self):
        worker=self.node("worker")
        gate=threading.Event()
        worker.serve("square",lambda x:{"s":x*x})
        worker.serve("slow",lambda:{"ok":gate.wait(3)})
        try:
            with self.assertRaises(TimeoutError):
                self.c.call("slow",{},timeout=.05)
            wait_for(lambda:self.c.status()["inflight"]==0)
        finally:
            gate.set()
        with futures.ThreadPoolExecutor(6) as pool:
            values=list(pool.map(lambda x:self.c.call("square",{"x":x},timeout=3)["s"],range(32)))
        self.assertEqual(values,[x*x for x in range(32)])

    def test_action_feedback_cancellation(self):
        server=self.node("server")
        stopped=threading.Event()
        def work(ctx):
            ctx.feedback({ "progress": 0 })
            deadline=time.monotonic()+4
            while time.monotonic()<deadline:
                if ctx.cancelled:
                    stopped.set()
                    ctx.check_cancelled()
                time.sleep(.01)
            return {"late":True}
        server.action("search",work,{"tag":"calibration"})
        self.assertEqual(self.c.list_actions(),{"search":{"tag":"calibration"}})
        goal=self.c.start_action("search",{})
        self.assertEqual(goal.feedback.get(.8),{"progress":0})
        with self.assertRaises(TimeoutError):
            goal.result(.01)
        self.assertTrue(goal.cancel())
        with self.assertRaises(CancelledError):
            goal.result(.5)
        self.assertTrue(stopped.wait(1))
        self.assertFalse(goal.cancel())
        self.assertTrue(goal.done() and goal.cancelled())

    def test_pubsub_bounded_and_record_replay(self):
        pub=self.node("pub")
        sub=self.c.subscribe("/events",maxsize=2)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"run.jsonl"
            with self.c.record(p,["/events","/other"]):
                for i in range(4):
                    self.assertEqual(pub.publish("/events",np.array([i])),1)
                pub.publish("/other",{"done":True})
            self.assertEqual(sub.dropped,2)
            self.assertEqual(sub.get(.5).item(),2)
            self.assertEqual(sub.get(.5).item(),3)
            with self.assertRaises(queue.Empty):
                sub.get(.01)
            with self.assertRaises(FileExistsError):
                with self.c.record(p,["/other"]):
                    pass
            sub.close()
            with self.assertRaises(BusClosed):
                sub.get()
            with self.c.subscribe("/events") as full,self.c.subscribe("/other") as flags:
                self.assertEqual(pub.replay(p),5)
                self.assertEqual([full.get(.5).item() for _ in range(4)],list(range(4)))
                self.assertEqual(flags.get(.5),{"done":True})
        self.assertEqual(self.c.status()["topics"],{})

    def test_broker_shutdown_interrupts_waiters(self):
        sub=self.c.subscribe("/events")
        self.b.close()
        with self.assertRaises(BusClosed):
            sub.get(2)
        with self.assertRaises(BusClosed):
            self.c.status()

    def test_real_child_process(self):
        env=dict(os.environ,NF_PORT=str(self.b.port),NF_TOKEN=self.b.token,
                 OPENBLAS_NUM_THREADS="1",PYTHONPATH=str(Path(_wire.__file__).resolve().parents[2]))
        child=subprocess.Popen([sys.executable,"-B","-c",CHILD],env=env,
                               stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            wait_for(lambda:child.poll() is not None or "announce" in self.c.list_services(),timeout=15)
            self.assertIsNone(child.poll(),"Child exited before registering")
            a=np.arange(4*120*64,dtype=np.float32).reshape(4,120,64)
            result=self.c.call("test/square",{"x":a},timeout=5)
            np.testing.assert_array_equal(result["value"],a*a)
            self.assertEqual(self.c.list_services()["test/square"],{"unit":"m2"})
            with self.c.subscribe("/signal") as signal:
                self.assertEqual(self.c.call("announce",{})["receivers"],1)
                np.testing.assert_array_equal(signal.get(2),np.arange(3))
            job=self.c.start_action("run",{"count":4})
            self.assertEqual(job.result(2),{"total":4})
            self.assertEqual([job.feedback.get(.5) for _ in range(4)],list(range(4)))
            job=self.c.start_action("run",{"count":1000})
            self.assertEqual(job.feedback.get(2),0)
            self.assertTrue(job.cancel())
            with self.assertRaises(CancelledError):
                job.result(2)
            with futures.ThreadPoolExecutor(1) as pool:
                pending=pool.submit(self.c.call,"wait",{},5)
                wait_for(lambda:self.c.status()["inflight"]==1)
                child.terminate()
                child.wait(timeout=5)
                with self.assertRaises(BusError):
                    pending.result(3)
            self.assertNotIn("child",self.c.list_nodes())
            self.assertEqual(self.c.list_services(),{})
            self.assertEqual(self.c.list_actions(),{})
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)


if __name__=="__main__":
    unittest.main()
