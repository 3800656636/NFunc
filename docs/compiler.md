# 混合编译器

NFunc 的编译器把 JSON 数据流图或 Python 构建的等价程序链接到显式注册的函数，生成可以检查、保存和重新加载的执行计划。一个计划也可以封装成新函数。示例在本地运行，保留了让远程服务使用相同接口的能力。

## 从模型判断到 Python 控制条件

下面的程序调用随包的独立倾倒分支。模型对每个物体给出向量化判断，Python 函数将批次结果约简为一个标量。程序可以继续将该标量用于分支。

```python
import json
from nfunc import Registry, Program, TensorSpec, compile_program
from nfunc.models import register

registry = Registry(allowed_effects=())
register(registry)
tip = registry.resolve("hinge.will_tip", provider="B")

@registry.function("batch.any", inputs={"flags": tip.outputs["tip"]},
                   outputs={"flag": TensorSpec("bool")})
def any_positive(flags):
    return {"flag": bool(flags.any())}

source = (
    Program(tip.inputs)
    .call("predict", "hinge.will_tip",
          {"body": "$body", "force": "$force"}, provider="B")
    .call("reduce", "batch.any", {"flags": "predict.tip"})
    .output(per_item="predict.tip", any_tip="reduce.flag")
)
plan = source.compile(registry)
inputs = {"body": [[1., .30, .15, .80, 1., .15]] * 2, "force": [1., 8.]}
result = plan.run(**inputs)
print(result["per_item"], result["any_tip"])

saved = json.dumps(plan.to_dict(), ensure_ascii=False)
reloaded = compile_program(json.loads(saved), registry)
registry.register(reloaded.as_spec("example.check", provider="lab"), reloaded.run)
print(registry.call("example.check", inputs))
```

`source.to_dict()` 导出可编辑的源图。通过 `plan.inputs`、`plan.outputs` 和 `plan.effects` 可以读到推断后的接口与所有可能发生的副作用。调用 `plan.as_spec()` 时需要指定函数名，签名保留程序对外的全部端口及副作用。

## 可交换格式

源图的 `format` 为 `nfunc.program/1`，省略时使用相同含义。锁定计划的 `format` 为 `nfunc.plan/1`。两者共同使用 [JSON Schema](../schemas/program.schema.json)。验证器需要在本地提供同目录的 `function.schema.json`。结构校验之后还需要编译器检查依赖图和连接。

以下程序可以直接保存为 `choose.json`。程序接受一个布尔输入，按条件选择整数。它只用到内置控制结构。

```json
{
  "format": "nfunc.program/1",
  "inputs": {"flag": {"dtype": "bool"}},
  "nodes": [
    {"id": "high", "const": 8, "type": {"dtype": "int32"}},
    {"id": "low", "const": 2, "type": {"dtype": "int32"}},
    {"id": "choice", "if": "$flag", "then": "high.value", "else": "low.value"}
  ],
  "outputs": {"result": "choice.value"}
}
```

把 `{"flag": true}` 存为 `inputs.json`。执行命令后得到 `{"result": 8}`。

```sh
python -m nfunc check choose.json
python -m nfunc compile choose.json -o choose.plan.json
python -m nfunc run choose.plan.json --inputs inputs.json
```

| 元素 | 约定 |
|---|---|
| `inputs` | 端口名到 TensorSpec 的映射，允许空对象 |
| `nodes` | 至多 4096 个节点，节点 ID 唯一，允许前向引用 |
| `outputs` | 返回名到引用的映射，至少一项 |
| `$x` | 程序输入 x |
| `node.port` | 节点输出，按最后一个点拆分 |
| `after` | 可选的节点 ID 数组，按顺序先执行列出的依赖 |

### 函数、常量与分支

调用写成 `{"id":"f","call":"provider.function","args":{"x":"$x"}}`。提供者和版本可通过 `provider` 与 `version` 字段固定。遇到歧义编译失败。所有入参均需提供，所有输出按声明命名。装载锁定计划时每个调用必须有提供者、版本及接口指纹 `fingerprint`。运行前再次绑定所有调用，已卸载或改过契约的实现会在本次执行开始前触发错误。接口指纹不包含实现代码或权重。要复现实验，仍需单独保存依赖与模型校验值。

常量节点使用 `type` 声明类型，`const` 存储数值、布尔值或规则张量，输出为 `value`。分支节点的 `if` 引用无单位的标量布尔值。两个分支的类型必须兼容，编译时检查两侧，执行时仅求值选中的引用及其依赖。若另一分支有独立输出或显式被其他节点依赖，该计算仍会按需执行。

所有节点都必须能从输出沿数据或顺序依赖到达。每次调用独立缓存结果。相同节点即使被多个输出引用也只计算一次。执行从按名称排序的结果端口开始，调用按参数名称排序依次求值。带副作用的先后关系应通过 `after` 或数据依赖声明。

### 有界循环

循环可用于优化、迭代推理或带次数上限的重试。先把单步逻辑注册成函数。复杂的一步可以是另一个已注册的计划。

```python
from nfunc import Program, Registry, TensorSpec

r = Registry()
i = TensorSpec("int32")

@r.function("step", inputs={"current": i, "target": i},
            outputs={"next": i, "done": TensorSpec("bool")})
def advance(current, target):
    value = current + 1
    return {"next": value, "done": value >= target}

p = (
    Program({"target": i})
    .constant("initial", 0, i)
    .call("loop", "step", {"current": "initial.value", "target": "$target"},
          repeat={"max_steps": 5, "carry": {"current": "next"}, "until": "done"})
    .output(value="loop.next", converged="loop.done")
    .compile(r)
)
assert p.run(target=3) == {"value": 3, "converged": True}
assert p.run(target=8) == {"value": 5, "converged": False}
```

`max_steps` 取 1 至 10000 的整数。`carry` 将下一轮输入名映射到上一轮输出名，每轮同时替换，其他输入保持初值。`until` 可省略，指定时需要一个标量布尔输出。循环至少执行一次，每轮执行后检查终止条件，返回最后一轮的全部输出。达到上限不代表成功，建议对外暴露停止信号。图本身仍须无环。

## 类型、权限与错误

- dtype、轴数、单位和语义标识必须兼容。需要转换时显式注册转换函数。每次调用有独立的符号维度作用域。编译器在各端口之间传递等式约束，能在执行前发现例如同一个批次同时要求 3 和 4 的冲突，未定的维度在执行时检查。
- `compile_program(source, registry, allowed_effects=())` 只接受无副作用的函数。省略该参数仍受注册表策略约束。静态策略覆盖两侧分支。CLI 通过 `--allow` 逐项授权。已注册的 Python 实现受宿主信任，副作用声明基于实现方承诺。注册表和执行计划不提供操作系统沙箱。
- 构图、图连接、类型或权限失败会抛出 `CompileError`，入口参数错误抛出 `SpecError`，运行时重新链接或处理器异常抛出 `ExecutionError` 并保留来源。已执行的外部操作没有自动回滚。
- JSON 保存控制流与函数引用，不能导入外部源码。加载计划前需要用宿主显式安装相应插件或连接服务。这里的通用执行目标是 NFunc 运行库。随包的独立 C99 导出器仅覆盖文档声明的示例模型。
