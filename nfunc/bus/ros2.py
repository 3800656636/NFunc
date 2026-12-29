"""Optional, explicit topic bridge. The caller owns both nodes and the ROS executor."""
from contextlib import ExitStack
import queue
import re
import threading

from . import _wire


def _nf_topic(topic):
    _wire.name(topic)
    if any(ch in topic for ch in "*?#"):
        raise ValueError("Only exact NFunc topic names may be bridged")
    return topic


def _ros_topic(topic, node):
    if not re.fullmatch(r"(/[A-Za-z_][A-Za-z_0-9]*)+", _wire.name(topic)):
        raise ValueError("Use fully qualified ROS topics without wildcards")
    resolve = getattr(node, "resolve_topic_name", None)
    if resolve is not None and resolve(topic) != topic:
        raise ValueError("ROS topic remapping outside the allowlist")
    return topic


class ROS2Bridge:
    """Create String endpoints for an explicit, non-overlapping set of topics.

    to_ros maps local -> ROS, from_ros maps ROS -> local. ROS2Bridge creates no
    broker, executor, command subscriptions, services or actions. Supply message_type
    only for API-compatible test doubles when std_msgs is not installed.
    """
    def __init__(self, node, ros_node, *, to_ros=None, from_ros=None, depth=10,
                 period=.02, message_type=None, max_bytes=1 << 20):
        if type(depth) is not int or not 1 <= depth <= 1024:
            raise ValueError("depth must be between 1 and 1024")
        if not 0 < period < float("inf"):
            raise ValueError("period must be finite and positive")
        if type(max_bytes) is not int or not 0 < max_bytes <= _wire.MAX_FRAME:
            raise ValueError("max_bytes must be between 1 and MAX_FRAME")
        outgoing = [(_nf_topic(a), _ros_topic(b, ros_node)) for a,b in (to_ros or {}).items()]
        incoming = [(_nf_topic(b), _ros_topic(a, ros_node)) for a,b in (from_ros or {}).items()]
        routes = outgoing + incoming
        if not routes:
            raise ValueError("Specify at least one direction explicitly")
        if len({a for a,_ in routes}) != len(routes) or len({b for _,b in routes}) != len(routes):
            raise ValueError("Bidirectional overlap or duplicated bridge endpoint")
        if message_type is None:
            try:
                from std_msgs.msg import String
            except ImportError as exc:
                raise RuntimeError("Load a ROS 2 environment with std_msgs") from exc
            message_type = String
        self._node = node
        self._message = message_type
        self._depth = depth
        self._limit = max_bytes
        self._lock = threading.RLock()
        self._closed = False
        self._out = []
        self.sent = self.received = self.rejected = 0
        self.last_error = None
        with ExitStack() as stack:
            for local, remote in outgoing:
                pub = ros_node.create_publisher(message_type, remote, depth)
                stack.callback(ros_node.destroy_publisher, pub)
                self._verify_topic(pub, remote)
                sub = node.subscribe(local, maxsize=depth)
                stack.callback(sub.close)
                self._out.append((sub, pub))
            if outgoing:
                timer = ros_node.create_timer(period, self._pump)
                stack.callback(ros_node.destroy_timer, timer)
            for local, remote in incoming:
                route = ros_node.create_subscription(message_type, remote, self._inbound(local), depth)
                stack.callback(ros_node.destroy_subscription, route)
                self._verify_topic(route, remote)
            self._stack = stack.pop_all()

    @staticmethod
    def _verify_topic(handle, expected):
        if getattr(handle, "topic_name", expected) != expected:
            raise ValueError("Unexpected ROS endpoint after remapping")

    @property
    def dropped(self):
        return sum(sub.dropped for sub,_ in self._out)

    def _failure(self, exc):
        self.rejected += 1
        self.last_error = (type(exc).__name__ + ": " + str(exc))[:256]

    def _pump(self):
        with self._lock:
            if self._closed:
                return
            for sub, pub in self._out:
                for _ in range(self._depth):
                    try:
                        value = sub.get(timeout=0)
                    except (queue.Empty, _wire.BusClosed):
                        break
                    try:
                        data = _wire.encode({"v":1, "value":value})
                        if len(data) > self._limit:
                            raise ValueError("Oversized bridge output")
                        message = self._message()
                        message.data = data.decode("utf8")
                        pub.publish(message)
                        self.sent += 1
                    except Exception as exc:
                        self._failure(exc)

    def _inbound(self, local):
        def receive(message):
            with self._lock:
                if self._closed:
                    return
                try:
                    text = message.data
                    if not isinstance(text, str) or len(text) > self._limit:
                        raise ValueError("Invalid or oversized bridge input")
                    data = text.encode("utf8")
                    if len(data) > self._limit:
                        raise ValueError("Oversized bridge input")
                    envelope = _wire.decode(data)
                    if (set(envelope) != {"v","value"} or type(envelope["v"]) is not int
                            or envelope["v"] != 1):
                        raise ValueError("Unsupported bridge message")
                    self._node.publish(local, envelope["value"])
                    self.received += 1
                except Exception as exc:
                    self._failure(exc)
        return receive

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._stack.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
