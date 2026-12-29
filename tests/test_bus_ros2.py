"""ROS 2 protocol checks only. These use test doubles and do not run ROS or DDS."""
import json
import queue
from types import SimpleNamespace
import unittest

import numpy as np

from nfunc.bus import Broker,Node
from nfunc.bus.ros2 import ROS2Bridge


class String:
    def __init__(self, data=""):
        self.data=data


class TestDouble:
    __test__ = False

    def __init__(self):
        self.pubs={}
        self.subs={}
        self.timers=[]

    def create_publisher(self,kind,topic,depth):
        if kind is not String:
            raise ValueError("String expected")
        out=[]
        self.pubs[topic]=p=SimpleNamespace(topic_name=topic,publish=out.append,history=out)
        return p

    def create_subscription(self,kind,topic,cb,depth):
        self.subs[topic]=s=SimpleNamespace(topic_name=topic,receive=cb)
        return s

    def create_timer(self,period,callback):
        self.timers.append(callback)
        return callback

    def destroy_publisher(self,handle):
        self.pubs.pop(handle.topic_name)

    def destroy_subscription(self,handle):
        self.subs.pop(handle.topic_name)

    def destroy_timer(self,handle):
        self.timers.remove(handle)


class TestBridgeProtocol(unittest.TestCase):
    def setUp(self):
        b=Broker()
        self.addCleanup(b.close)
        self.node=Node("bridge-test",port=b.port,token=b.token)
        self.addCleanup(self.node.close)
        self.ros=TestDouble()

    def bridge(self,**kw):
        return ROS2Bridge(self.node,self.ros,message_type=String,**kw)

    def test_array_round_trip_and_cleanup(self):
        with self.node.subscribe("out") as q:
            with self.bridge(to_ros={"in":"/send"},from_ros={"/recv":"out"}) as bridge:
                value=np.arange(12,dtype=np.int16).reshape(4,3)
                self.node.publish("in",value)
                self.ros.timers[0]()
                message=self.ros.pubs["/send"].history[0]
                self.assertEqual(json.loads(message.data)["v"],1)
                self.ros.subs["/recv"].receive(message)
                received=q.get(.5)
                self.assertEqual(received.dtype,value.dtype)
                np.testing.assert_array_equal(received,value)
                self.assertEqual((bridge.sent,bridge.received,bridge.rejected),(1,1,0))
        self.assertFalse(self.ros.timers or self.ros.pubs or self.ros.subs)
        self.assertEqual(self.node.status()["topics"],{})

    def test_routes_explicit_and_disjoint(self):
        for args in ({},{"to_ros":{"x":"topic"}},{"to_ros":{"in*":"/events"}},
                     {"to_ros":{"in":"/a"},"from_ros":{"/a":"out"}},
                     {"to_ros":{"in":"/a"},"from_ros":{"/b":"in"}}):
            with self.assertRaises(ValueError):
                self.bridge(**args)
        self.ros.resolve_topic_name=lambda value:"/remapped"
        with self.assertRaises(ValueError):
            self.bridge(to_ros={"in":"/events"})
        self.assertFalse(self.ros.pubs or self.ros.subs)

    def test_no_remote_routing_and_invalid_input(self):
        with self.node.subscribe("in") as sub:
            with self.bridge(from_ros={"/recv":"in"},max_bytes=128) as b:
                self.assertFalse(self.ros.timers or self.ros.pubs)
                send=self.ros.subs["/recv"].receive
                for bad in ('{"v":1,"value":1,"topic":"out"}','{"v":1,"op":"invoke"}',
                            '{"v":3,"value":1}',"not JSON","x"*129,
                            '{"v":1,"value":{"$nfunc.array":"|O","shape":[2],"data":""}}'):
                    send(String(bad))
                self.assertEqual(b.rejected,6)
                with self.assertRaises(queue.Empty):
                    sub.get(.01)
                send(String('{"v":1,"value":{"x":3}}'))
                self.assertEqual(sub.get(.5),{"x":3})
                self.assertEqual(b.received,1)

    def test_partial_start_cleanup(self):
        def fail(*args):
            raise RuntimeError("no timer")
        self.ros.create_timer=fail
        with self.assertRaises(RuntimeError):
            self.bridge(to_ros={"in":"/send"})
        self.assertFalse(self.ros.pubs)
        self.assertEqual(self.node.status()["topics"],{})


if __name__=="__main__":
    unittest.main()
