# 第三方实现接入指南 · v1 本机调用

本文给出一种可选的本机调用方式。调用端和提供端都能独立开发。参考代理负责本机连接与请求转发，计算由提供端拥有。这里覆盖函数发布、发现和调用，未要求客户端实现话题或动作。

## 运行一次双端互操作

将本指南所在目录的上一级作为工作目录。环境需有 Node.js 和 Python 3.10 以上版本，Python 需安装 NumPy 和 NFunc 参考运行库。以下命令启动临时代理并自动清理。

```sh
python examples/check_interop.py
```

- [独立提供者](../examples/independent_provider.py) 只依赖 Python 标准库与 NumPy。示例在独立进程中加载给定的一份模型权重。它以 B 的相同接口替代参考实现，故两者应分开部署。
- [独立调用者](../examples/independent_client.mjs) 仅使用 Node.js 内置模块。它从目录发现函数，校验声明与地址，提交 3 N 和 7 N 两项查询。
- [测试驱动](../examples/check_interop.py) 使用参考代理启动两端。它还将参考实现生成的计划保持原样，改为连接独立提供端，复核 768 次预测和非法输入处理。缺少 Node.js 时可加 `--python-only`，该模式不包含跨语言检验。

这组测试使用同一批权重，检验调用互通和数值复现。独立开发的另一个模型仍需重新验证行为。

## 实现同一条调用路径

**连接。** 参考代理仅监听 127.0.0.1。端口和临时共享令牌分别由 NFUNC_PORT 与 NFUNC_TOKEN 提供。每帧使用 4 字节无符号大端长度，随后是相应字节数的 UTF-8 JSON 对象，最长 16 MiB。握手帧控制在 4096 字节以内。每个节点使用不同名称。示例仅用于共同信任的本机进程。

**握手。** 代理先发 `{"left":"…"}`。两端各生成 32 字节随机数，以小写十六进制表示 left、right。用现有标准库的 HMAC-SHA256，键为令牌的 UTF-8 字节，消息按下方固定字段顺序使用紧凑 UTF-8 JSON，无 ASCII 强制转义。示例中的省略号需替换为实际值。

```json
{"v":1,"role":"client","name":"lab","left":"…","right":"…"}
```

节点发送 `{"node":"lab","right":"…","proof":"…"}`，proof 为小写十六进制摘要。代理回传 proof，节点将 role 换为 broker 后用标准库的定时安全比较验证。不匹配时关闭连接。请勿在日志中打印令牌。该握手不加密后续通信。

**地址。** 先按[接口规范](specification.md)计算指纹。将 `[name,provider,version,fingerprint]` 以紧凑 JSON 数组编码，取 UTF-8 字节的 SHA-256 小写十六进制结果，前加 `/nfunc/1/`。实际输入可核对[固定测试向量](../examples/contract-vector.json)。

**消息。** 以下字段占位符表示相应的 JSON 值。每个未完成请求使用唯一 id。提供端返回的 ticket 由代理给出。客户端应按 id 关联响应。一个可并发的实现应能处理交错帧。

| 方向 | 字段 |
|---|---|
| 提供者 → 代理 | op=register，id，type=service，name=地址，spec=完整声明 |
| 使用者 → 代理 | op=list，id，type=service |
| 代理 → 使用者 | kind=reply，id，value=地址与声明组成的字典 |
| 使用者 → 代理 | op=invoke，id，type=service，name=地址，inputs=参数字典 |
| 代理 → 提供者 | kind=run，ticket，type=service，name，inputs |
| 提供者 → 代理 | op=complete，ticket，value=结果字典。失败时使用 error 字符串 |
| 代理 → 使用者 | kind=reply，id，value=结果。非空 error 或 remote 表示失败，cancelled 为真表示已取消 |
| 使用者 → 代理 | op=cancel，id，target=原请求 id。代理可向提供端发送 kind=abort 和 ticket |
| 退出 | op=unregister，type=service，name，id 注销单项。op=bye 和 id 断开节点 |

**张量。** 小型输入可按端口声明使用 JSON 数值或列表。数组数据也可封装成下列对象。数据按行优先排列，以标准 Base64 传输。类型采用明确字节序的 NumPy dtype 字符串，此例为两个布尔值 false、true。一个数组最多 8 MiB。读取前应检查类型、形状、字节数和有限值。

```json
{"$nfunc.array":"|b1","shape":[2],"data":"AAE="}
```
