# NFunc 参考运行时 · 本机通信

一个进程可同时提供神经函数、调用其他节点、接收观测和汇报后台任务。运行库把注册信息、数组和执行结果送到目标进程。模型权重保留在提供端。节点之间传输数据，接收方只执行自己已经注册的处理器。

本机运行只依赖 Python 标准库和 NumPy。以下介绍协议的本机参考实现。第 5 节描述外部系统的可选适配器，协议兼容性与安装该适配器无关。

## 1. 最小示例

```python
import numpy as np
from nfunc.bus import Broker, Node

with Broker() as broker:
    local = dict(port=broker.port, token=broker.token)
    with Node("source", **local) as a, Node("client", **local) as b:
        a.serve("/signal/energy", lambda x: {"value": (x * x).mean(axis=-1)},
                spec={"unit": "V^2", "axis": -1})
        print(b.list_services())
        x = np.arange(12, dtype=np.float32).reshape(3, 4)
        print(b.call("/signal/energy", {"x": x}, timeout=2))
        with b.subscribe("/events", maxsize=8) as events:
            a.publish("/events", {"window": 3})
            print(events.get(timeout=2))
```

不同进程可分别创建节点。由启动程序将相同的端口与令牌经本地私有环境传给它们。令牌应随机生成，避免打印到日志或保存进项目。提供服务的进程可以调用 `node.serve_forever()` 等待退出。通过 `with` 或 `close()` 释放节点与代理。

### 带类型的函数

通用 RPC 接受字典作为参数与结果，`spec` 只是声明。若要把编译器的函数契约带入跨进程调用，使用 `nfunc.remote.expose(provider_node, registry)` 注册、`nfunc.remote.discover(client_node)` 检查声明、`nfunc.remote.connect(client_node, client_registry)` 绑定本地代理。服务地址包括契约指纹。进程断开后，后续请求会失败。变更契约时重新发现和绑定，勿将旧声明与新实现混用。

## 2. 调用、订阅与发现

| 接口 | 行为 |
|---|---|
| `Broker(port=0, token=None)` | 立即监听 127.0.0.1。默认使用空闲端口和随机令牌 |
| `Node(name, port=..., token=..., timeout=5, workers=16)` | 立即认证并注册。名称须唯一，长度为 1 到 256 个可打印字符 |
| `list_nodes()`、`list_services()`、`list_actions()` | 返回节点名称列表或从服务名到声明的映射 |
| `status()` | 返回服务与动作的提供者、话题订阅节点和在途请求数量 |
| `wait_for_service(name, timeout=10, kind="service")` | 等待服务出现，返回声明。也接受 `kind="action"` |
| `serve(name, handler, spec=None)` | 注册 `handler(**inputs) -> dict`，成功返回表示代理已确认 |
| `unregister(name, kind="service")` | 撤销本节点的注册。已开始的处理器可以继续运行 |
| `call(name, inputs, timeout=10)` | 请求并等待一个结果。超时抛出 `TimeoutError`，迟到结果丢弃 |
| `subscribe(topic, maxsize=64)` | 返回订阅对象，队满时淘汰最旧消息，计入 `sub.dropped` |
| `sub.get(timeout=...)` | 返回下一条消息。等待超时抛出 `queue.Empty`，关闭并读空后抛出 `BusClosed` |
| `publish(topic, value)` | 返回代理接受消息时的订阅节点数。同一节点重复订阅仅计一次 |

每个处理器在工作线程运行，允许调用其他服务。超过并发上限会明确返回 `RemoteError`。涉及同一可变状态时，提供方应主动串行化访问。应用异常通过 `RemoteError` 返回摘要。连接和发现错误属于 `BusError`。掉线节点的服务、订阅和未完成请求由代理清理。当前按 TCP 断开判定掉线，未实现自动重连或网络分区下的主从切换。

## 3. 有反馈、可取消的动作

下例中的 `a` 和 `b` 沿用上面的两个活动节点。

```python
import time
from concurrent.futures import CancelledError

def sweep(ctx, steps):
    for i in range(steps):
        ctx.check_cancelled()
        ctx.feedback({"step": i})
        time.sleep(0.02)
    return {"completed": steps}

a.action("/calibrate", sweep)
job = b.start_action("/calibrate", {"steps": 100})
print(job.feedback.get(timeout=1))
job.cancel()
try:
    print(job.result(timeout=2))
except CancelledError:
    print("已取消")
```

`start_action` 的超时只限制等待代理确认。任务结果由 `job.result(timeout=...)` 等待，等待超时后仍可再次查询。成功取消表示代理停止转发该任务的结果并通知处理器。处理器通过 `ctx.cancelled` 或 `ctx.check_cancelled()` 协作停止。已经执行的操作不会自动回滚，普通服务超时也无法撤销已发生的副作用。不要将取消当作设备急停。

## 4. 记录、回放与传输约定

```python
with b.record("observations.jsonl", ["/signal", "/events"]) as _:
    a.publish("/signal", np.arange(8, dtype=np.float32))
    a.publish("/events", {"ready": True})

count = b.replay("observations.jsonl", speed=0)
```

记录器仅写入指定话题的相对时间、话题名与消息体。按接收顺序写入新文件，路径已存在时拒绝覆盖。默认队列最多 256 条，发生丢弃会在退出上下文时报告。回放以 0 表示尽快发送，以 1 表示原速度，以 2 表示两倍速。回放只重新发布话题，订阅者可能据此采取操作。仅在受控环境回放可信记录。

本机协议使用四字节大端长度和 UTF-8 JSON。只传输字符串键的字典、列表、有限数值、布尔、空值及 NumPy 数值数组。元组变为列表，普通 NumPy 数值标量变为 Python 标量。数组按 C 顺序编码，保留形状和字节序。键 `$nfunc.array` 为保留字段。单个数组的原始字节上限 8 MiB，单帧编码后上限 16 MiB。拒绝对象数组、任意 Python 对象和不可执行为数据的类型。代理最多接受 128 个连接。单连接发送队列超过 256 帧或 64 MiB 时断开慢节点以限制积压。

本机认证使用随机数和共享令牌进行双向 HMAC 校验。该设计面向同一信任域的本机进程。传输无额外加密，令牌持有者可以发现、订阅、发布和注册服务。不要把端口转发到不可信网络。针对远程模型应另行设计隔离、权限与加密传输。

## 5. 可选的 ROS 2 话题桥

`nfunc.bus.ros2.ROS2Bridge` 把调用方提供的 ROS 2 节点连接到本机总线。支持 `std_msgs/msg/String` 封装的 NFunc 数据消息。运行前需在可导入 `rclpy` 与 `std_msgs` 的环境安装 NFunc。这里采用 [ROS 2 的 Python 发布接口](https://github.com/ros2/examples/blob/rolling/rclpy/topics/minimal_publisher/examples_rclpy_minimal_publisher/publisher_member_function.py)。

```python
import os
import rclpy
from nfunc.bus import Node
from nfunc.bus.ros2 import ROS2Bridge

rclpy.init()
ros = rclpy.create_node("nfunc_topics")
try:
    with Node("bridge", port=int(os.environ["NF_PORT"]),
              token=os.environ["NF_TOKEN"]) as local:
        with ROS2Bridge(local, ros,
                        to_ros={"/nf/status": "/lab/nf_status"},
                        from_ros={"/lab/observations": "/nf/observations"}) as bridge:
            rclpy.spin(ros)
finally:
    ros.destroy_node()
    rclpy.shutdown()
```

只填 `to_ros` 或 `from_ros` 即为单向。映射至少包含一项。ROS 侧采用完整话题名，禁止通配符、重复端点和映射后改变目标地址。入站消息只能发往管理员配置的本地话题。消息体无法选择其他路由，也不能请求服务或启动动作。跨多个桥部署时由部署者避免环路。

`String.data` 是形如 `{"v":1,"value":{"ready":true}}` 的 JSON 字符串。入站要求严格的版本和字段匹配，默认每条最多 1 MiB。数组沿用本机数据编码。ROS 侧按执行器计时器轮询出站队列，默认周期 20 毫秒、深度 10。通过 `bridge.sent`、`received`、`rejected`、`dropped` 和 `last_error` 观察桥的运行。启用桥会在所选 ROS 域公开指定内容或接收外部输入。仅在可信域使用，避免连接控制设备的敏感路径。

## 6. 复核范围

在项目根目录运行以下命令。

```sh
python -B -m unittest discover -s tests -p "test_bus*.py" -v
```

本机通信测试包含独立 Python 子进程、数组调用、发布订阅、动作反馈、取消、异常退出清理和消息回放。ROS 2 适配测试注入了模拟节点，用于验证编解码、话题约束与资源回收。当前机器未配置真实的 ROS 2 执行器及 DDS，尚需在目标 ROS 2 环境验证。该话题桥不包含原生 ROS 服务、动作映射或设备驱动。
