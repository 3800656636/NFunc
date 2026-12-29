# NFunc Runtime 与开发者接口

## 1. 写一个插件

安装插件时提供单个 `register(registry)`。整个插件先写入临时注册表，全部成功后一次提交。主程序可以直接调用 `registry.install(register)`。以下代码保存为 `my_ops.py`。

```python
from nfunc import TensorSpec

def register(r):
    signal = TensorSpec("float32", ("B","T"), semantic="signal")
    energy = TensorSpec("float32", ("B",), semantic="energy")

    @r.function("my.energy", provider="cpu", inputs={"x": signal}, outputs={"energy": energy})
    def energy_op(x):
        return {"energy": (x*x).mean(axis=1)}
```

在文件所在目录运行 `python -m nfunc catalog --plugin my_ops:register`。发布独立 Python 包时可在其 pyproject.toml 中提供如下入口。

```toml
[project.entry-points."nfunc.plugins"]
my_ops = "my_ops:register"
```

`python -m nfunc plugins` 只列出已安装入口名。用 `--plugin my_ops` 明确加载。只有进程启动者可选择插件，图程序与启动清单不包含任意导入路径。安装或导入 Python 代码具有当前用户权限。

## 2. 部署同一份程序

在项目根目录运行下列命令。

```sh
python -m nfunc check examples/workers.json
python -m nfunc compile examples/hinge.program.json --models -o plan.json
python -m nfunc launch examples/workers.json --models --run plan.json --inputs examples/body.json
```

`launch --run` 选择空闲端口和临时令牌。父进程会启动代理和清单指定的工作进程。每个工作进程只暴露被选中的函数。所有节点完成注册后才开始发现和执行。启动失败、一个节点提前退出或运行结束时回收这些进程。当前版本按函数名分配职责，同名的不同模型由同一工作进程提供。没有自动故障切换或跨机器部署。

常驻部署时在受信任的终端环境中生成一次私有随机令牌，通过环境将相同值传给各进程。Windows PowerShell 示例可在父终端运行以下命令，再从该终端启动子进程。不要把令牌写进项目或命令历史。

```powershell
$env:NFUNC_TOKEN = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:NFUNC_PORT = '7456'
python -m nfunc launch examples/workers.json --models
```

其他继承该环境的客户端进程可运行以下命令。也可用 `broker` 加多个 `serve --name NAME --models --select FUNCTION` 单独启动节点。

```sh
python -m nfunc graph
python -m nfunc catalog --remote
python -m nfunc run plan.json --remote --inputs examples/body.json
python -m nfunc host plan.json --remote --name planner --function lab.suggest
```

最后一行在前台托管计算图，额外开放 `/batch/lab.suggest` 动作。另一个客户端可使用 `python -m nfunc call lab.suggest --remote --inputs examples/body.json`。批处理动作用 `{"items":[...]}` 请求，按顺序执行，在项目之间检查取消信号并发送进度。退出用 Ctrl+C。

## 3. 连接数据流

本机代理上可分别启动以下命令。先订阅再发布。结果订阅命令按默认超时等待一条消息。长时间无人发布时可调大 --timeout。

```sh
python -m nfunc stream plan.json /body /prediction --name live --remote
python -m nfunc echo /prediction --timeout 90
python -m nfunc publish /body examples/body.json
```

`stream` 使用有界队列，满载时丢弃最老一条。支持 --queue、--count。遇到非法输入立即失败，避免重复使用旧预测。自行编排时应避免环路。若需回放，先用 `python -m nfunc record samples.jsonl /body --seconds 20`，再用 `python -m nfunc replay samples.jsonl`。含动作的系统应把回放隔离到离线环境。

## 4. 记忆、显式干预和扩展

[反馈示例](../examples/feedback.py) 展示如何用 Memory 保存跨轮命题。read 将输入口映射到槽位，write 将槽位映射到计划输出口。每轮先取得一致快照，校验所有绑定，运行计划并验证结果，再提交写入。执行失败保留原记忆。计划中的外部 I/O 无法由内存事务撤销。revision 可用于拒绝过时写入。一个 Memory 实例对应一条状态流，独立会话应使用不同实例。

[PyTorch 示例](../examples/torch_patch.py) 通过 register_module 把可信评估模型注册为函数。输入顺序优先显式传入 order。intercept 只在上下文内观察或更改指定模块的单张量输出，退出时卸载钩子，异常路径也执行清理。须使用 eval 模式并关闭梯度。目前以 NumPy 在 CPU 上传递激活，不保证零复制、可微训练或特定设备的实时性能。监听位置由调用方给出。

逆向发现和异构知识融合只提供 [Extractor 与 Fusion 协议](../nfunc/extensions.py)。系统不根据名字猜测语义，不自动修改宿主权重，也不会自动训练转换网络。
