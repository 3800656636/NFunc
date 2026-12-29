# NFunc SDK 0.1.1 开发预览版

本版与函数协议 v1 保持兼容。新增独立的 Python 提供端、Node.js 调用端和跨语言测试向量。已安装 SDK 和 Node.js 的环境可以运行 `python examples/check_interop.py`。

## 软件交付范围

SDK 包括有类型的函数接口、Python 插件、混合图编译器、本机通信与程序调度、记忆、显式 PyTorch 中间层干预、两个示例模型领域，以及命令行工具。协议及接口仍可能在后续预览版中调整。

源码包附测试和示例。安装 wheel 后也可以从 Python 数据目录的 `share/nfunc` 找到文档、示例和 Schema。离线演示依赖本地已有 NumPy。实际执行 `torch_patch.py` 需要另有 PyTorch。系统没有联网下载权重的流程。

| 已验证的本地路径 | 仍需专门验证 |
|---|---|
| Windows Python 进程、回环通信、真实模型示例 | Linux、macOS、ARM 以及高负载长期部署 |
| 单进程、多工作进程、话题、动作、取消、断连与回放 | 多机网络、故障转移、硬实时保证 |
| C99 动力学专用导出 | 通用计算图的其他原生后端 |
| ROS 2 桥的模拟节点和消息协议测试 | 安装了 ROS 2 的真实节点及 DDS 网络 |
| 明确指定位置的推理干预与恢复 | 任意网络逆向提取及异构表征融合，保留协议 |

本版核心通信仅监听 127.0.0.1，适用于共同信任的本机进程。共享令牌用于接入认证，不提供各用户之间的隔离与逐项权限控制。调用截止只限定等待时间，已执行的 Python 逻辑或外部操作可能继续运行。不要在没有单独验证和保护的情况下用于实体控制。

## 复核

在项目根目录执行。可选依赖未安装时，测试会标明跳过原因。若要复验模型迁移精度，请查阅 [模型说明](models.md) 中的归档要求。绝大部分测试只用随包模型。

```sh
python -m pip install ".[test]"
python -m unittest discover -s tests -v
python examples/distributed.py
python examples/graph_node.py
python examples/feedback.py
```

本机有 gcc、clang 或 cc 时，`tests.test_models_c99` 还会构建并运行原生程序。PyTorch 测试建议在已有对应环境中单独执行 `python -m unittest tests.test_torch -v`。

## 创建自己的发行包

```sh
python -m pip wheel . --no-deps -w dist
```

当前版本用于项目内部审阅，尚未向包索引或公开代码托管网站提交。项目所有者尚未指定对外开源许可证，示例模型和数据的分发条件应分别核实。项目名和包名是本地开发名称，未确认公共索引的占用情况。
