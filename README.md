# NFunc · 神经网络编程协议与参考实现

**协议 v1 草案**　[阅读协议](docs/protocol.md) · [独立实现接入指南](docs/interop.md) · [兼容性样例](examples/contract-vector.json)

NFunc 是一套面向神经网络的编程系统。开发者按同一份协议发布神经函数、调用他人提供的能力，并把组合程序作为新函数交给其他应用复用。实现可以使用不同的语言和执行引擎。协议规定开发者之间需要共同遵守的行为。

## Python 参考实现 0.1.1

开发预览版 · Python ≥ 3.10，NumPy ≥ 1.24。其他语言可独立实现协议。

NFunc 把神经模型、普通 Python 算法和带记忆的程序声明成有类型的函数。编译器检查它们能否连接，选定实现，生成可保存的执行计划。运行时可以在同一个 Python 进程中执行，也可以把函数放到多个本机进程里，使用同一份计划调用。

| 入口 | 用途 |
|---|---|
| [接口规范](docs/specification.md) · [JSON Schema](schemas/) | 定义函数、张量、模型实现、版本和兼容性 |
| [混合编译器](docs/compiler.md) | 图程序、条件、有界循环、计划锁定、组合复用 |
| [运行和开发指南](docs/runtime.md) | Python 插件、记忆、PyTorch 中间计算和多进程启动 |
| [运行时通信](docs/bus.md) | 节点、发现、话题、服务、动作、录制和回放 |
| [示例模型与原生导出](docs/models.md) | 动力学、声音和专用 C99 后端 |
| [测试与发布说明](docs/release.md) | 支持范围、复验方式和分发边界 |

## 快速开始

在解压后的项目目录用 Python 运行下列命令。若使用附带的 wheel，可用 `python -m pip install 路径/nfunc_sdk-0.1.1-py3-none-any.whl` 替代第一行。已经装好 NumPy 时，安装 wheel 可以加 `--no-index --no-deps`。开发模式也可以在项目根目录直接运行 `python -m nfunc`。

```sh
python -m pip install .
python -m nfunc --version
python -m nfunc catalog --models
python -m nfunc compile examples/hinge.program.json --models -o hinge.plan.json
python -m nfunc run hinge.plan.json --models --inputs examples/body.json
python -m nfunc launch examples/workers.json --models --run hinge.plan.json --inputs examples/body.json
```

最后两行使用同一个锁定计划。第一行在本地执行。第二行启动临时代理和三个独立工作进程，发现函数、运行计划、返回结果并关闭进程。示例物体的仿真建议约为 4.751659 N，预测触线且未倒。仅当 `valid` 对应位置为真时解释输出。该示例不控制实体设备。

## 写第一个程序

下面的程序把提取出的倾倒判断与自定义 Python 函数连接起来。示例无需训练，新增算法和内置实现使用同一套接口。

```python
import nfunc as nf
from nfunc.models import register

r = nf.Registry(allowed_effects=())
r.install(register)
model = r.resolve("hinge.will_tip", provider="B")
flag = nf.TensorSpec("bool", ("B",), semantic="demo.review")

@r.function("review", inputs={"tip": model.outputs["tip"]}, outputs={"flag": flag})
def review(tip):
    return {"flag": tip.copy()}

plan = (
    nf.Program(model.inputs)
    .call("predict", "hinge.will_tip", {"body": "$body", "force": "$force"}, provider="B")
    .call("logic", "review", {"tip": "predict.tip"})
    .output(review="logic.flag")
    .compile(r)
)
print(plan.run(body=[[1, .30, .15, .8, 1, .15]], force=[7.0]))
```

## 更多示例

安装后在项目目录分别执行。仅最后一项依赖 PyTorch。

```sh
python examples/distributed.py
python examples/graph_node.py
python examples/feedback.py
python examples/torch_patch.py
```

- `distributed.py` 用同一份锁定计划比较声音、动力学任务本机和独立进程的结果。
- `graph_node.py` 将一个计算图作为服务、批处理动作和流处理节点运行。
- `feedback.py` 把神经判断和普通计数函数组合，跨轮保存连续判断结果。
- `torch_patch.py` 显式指定一个内部位置，观察、修改并撤销激活，权重保持冻结。

## 设计边界

本地参考实现可以在 CPU 上独立运行。示例内置的两类模型可以分别注册和调用。逆向搜索、自动命名和异构模型内部表征融合留在 `nfunc.extensions` 的协议中，尚无默认实现。当前可直接操作使用者明确给出的函数与内部位置。

可执行插件只能来自受信任的本地代码。用户提交的图文件不能自行安装依赖、导入 Python 模块或启动任意命令。开发版只面向受信任的本机环境。
