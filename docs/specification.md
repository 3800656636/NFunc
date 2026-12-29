# NFunc 神经网络编程协议 v1 草案 · 函数声明与类型

本文约定跨实现可交换的数据。协议与参考实现分别版本化。遵循下方声明规则的开发者可用任意语言实现函数。完整角色和行为约定见[协议总则](protocol.md)，通信格式见[接入指南](interop.md)。

## 声明一个函数

```json
{
  "abi": "nfunc.function/1",
  "name": "lab.score",
  "provider": "my_network",
  "version": "1.0.0",
  "inputs": {"feature": {"dtype":"float32","shape":["B",64],"semantic":"lab.embedding.v1"}},
  "outputs": {"score": {"dtype":"float32","shape":["B"],"semantic":"lab.score"}},
  "effects": [],
  "description": "One score per example"
}
```

每份实现的唯一键为 `(name, provider, version)`。逻辑名称解释调用意图，提供者定位实现，版本为无前导零的三段数。没有显式给出提供者或版本时必须恰好匹配一项。重复键拒绝注册，替换须显式注销并重新注册。公开调用必须保持行为约定，语义变化应调整版本。给旧计划换实现应重新链接并复跑验收用例。

| 字段 | 规则 |
|---|---|
| `abi` | 固定为 `nfunc.function/1`，省略时补入该值 |
| `name, provider` | 以 ASCII 字母或下划线开始，可含数字、点和短横线，最长 127 字符。provider 默认 local |
| `version` | 默认 1.0.0，解析时不推测最新版本 |
| `inputs, outputs` | 端口名到张量声明。输入可空，输出至少一个。端口名以字母或下划线开始，限 ASCII 字母、数字及下划线，最长 63 字符 |
| `effects` | 默认空数组。支持 state、io、random、actuate，不可重复。分别表示状态读写、外部输入输出、随机性和设备动作 |
| `description` | 可省略，最长 4096 字符，不参与链接身份判断 |

## 张量与参数传递

- 支持 bool、带符号及无符号 8/16/32/64 位整数、float16/32/64。标量 shape 为 []。秩最大 16。每一维是非负 31 位整数或合法端口标识符。
- 同一次函数调用中同名维度必须相等。不同节点各自拥有维度变量，连接端口时统一约束。编译期能确定的矛盾会拒绝编译，动态尺寸由运行时检查。记忆槽在初始化时固定实际尺寸。
- 端口的 dtype、unit、semantic 必须一致。后两项缺省为空串，空值不匹配已标注值。数值单位和语义的长度上限分别为 128 和 256。系统不隐式转换单位、补齐维度或猜测语义。转换须由显式注册的适配函数完成。
- ndarray 和 NumPy 标量必须精确匹配 dtype。JSON 列表或 Python 数值可按声明转换。整数须检查范围，整数端口不接收小数，布尔量独立处理。浮点数应为有限值。若计算可能无解，约定额外返回 valid 布尔掩码并忽略无效行。
- 处理器采用命名调用 `handler(**inputs) -> dict`。字典必须恰好包含声明的端口。标量交给 Python 时为内置数值类型。调用边界为按值传递，数组输入与返回值都会隔离。写内存、发消息或保存状态必须通过显式接口与相应声明。

## 链接与验证

归一化声明包含默认值，effects 按字典序排列。移除 provider 和 description 后，将对象键排序，使用紧凑的 UTF-8 JSON，计算 SHA-256 十六进制指纹。执行计划另行固定 provider、version 和指纹。因此切换实现须显式重新编译。指纹覆盖接口，不能证明两份权重有相同输出。分发者应单独记录参数校验值和行为测试，示例见 `nfunc/models/data/manifest.json`。

`Registry()` 适用于开发者主动加载的受信任代码，可指定 `allowed_effects=()` 仅接受纯调用。CLI 默认仅允许纯调用，额外作用由用户逐个添加 `--allow`。声明由插件作者负责，策略不隔离恶意插件。状态型实现按单项绑定串行执行。共享资源的并发保护由资源提供者负责。

## 交换文件和验证器

| 格式 | 规范 | 运行检查 |
|---|---|---|
| nfunc.function/1 | [function.schema.json](../schemas/function.schema.json) | FunctionSpec.from_dict |
| nfunc.catalog/1 | [catalog.schema.json](../schemas/catalog.schema.json) | 键冲突与字段完整性 |
| nfunc.program/1 与 nfunc.plan/1 | [program.schema.json](../schemas/program.schema.json) | compile_program 进行类型、控制流和链接检查 |
| nfunc.launch/1 | [launch.schema.json](../schemas/launch.schema.json) | 节点名称唯一，函数提供职责互斥 |

JSON Schema 使用 Draft 2020-12。`nfunc.example` 只是 schema 标识，离线解析请用本地文件注册，不需要对外请求。Schema 检查结构，执行规范还要求语义约束、数值类型和引用约束。CLI 示例为 `python -m nfunc check examples/hinge.program.json --models`。运行 `python -m unittest tests.test_sdk.Schemas` 需要 jsonschema 和 referencing。

跨进程服务在 `/nfunc/1/` 前缀下按实现和契约寻址。节点断开后代理清理登记，已发现的客户端保留快照。相同地址重新上线可以再次应答。契约改变时需重新发现并编译，禁止隐式绑定到其他服务。
