# 模型插件、运行示例与 C99 导出

NFunc 将动力学和声音作为两个独立的插件示例。它们遵循与第三方插件相同的注册接口。安装插件后，权重按首次调用加载。运行只需要 NumPy 和本机的包数据，无需网络、PyTorch、模拟器或训练工程。

```python
from nfunc.models import register
from nfunc.registry import Registry

registry = Registry()
specs = registry.install(register)
print([(s.name, s.provider) for s in specs])
```

## 接口目录

以下版本均为 `1.0.0`。B 表示同一次调用共享的批大小。数组参数要求精确 dtype。普通数值列表经接口验证后转换为声明的 dtype。

| 名称 | 提供者 | 输入 | 输出 |
|---|---|---|---|
| `hinge.will_tip` | A 或 B | body, force | tip |
| `hinge.reaches_wire` | A 或 B | body, force, wire | reach |
| `hinge.critical_force` | A 或 B | body | force, valid |
| `hinge.plan` | hybrid | body, wire | force, valid |
| `sound.encode` | dsp | samples | tokens |
| `sound.classify` | audio | tokens | repeat, bandlimit, program |

共有 9 项可绑定声明。存在多个提供者时显式传入 `provider`。两个动力学检查点来自同一架构，参数分别保存在独立文件。声音模型是另一种时序结构。两类模型的接口独立，本示例不实现内部表征的异构融合。

## 动力学

```python
body = [[1., .30, .15, .80, 1., .15]]
print(registry.call("hinge.will_tip", {"body": body, "force": [4.75]}, provider="B"))
output = registry.call("hinge.plan", {"body": body, "wire": [.15]})
if output["valid"][0]:
    print(float(output["force"][0]))  # 约 4.751659 N
```

体参数 `body` 是 float64[B,6]，依次为质量 kg、高度 m、宽度 m、受力点高度占比、阻尼系数 1/s、推力持续时间 s。质量 0.4 到 2 kg，高度 0.12 到 0.47 m，宽高比 0.25 到 0.85，受力高度占比 0.5 到 0.98，阻尼 0.1 到 3，持续时间 0.05 到 0.225 s 且以 5 ms 为步长。`force` 为 float64[B]，单位 N。`wire` 为 float64[B]，表示标记线的水平位置占高度的比例，范围 0.05 到 0.40。所有布尔返回值是 bool[B]。

`will_tip` 独立运行原模型中已导出的分支。`reaches_wire` 依赖完整分支组和水平方向读出，通过 1.5 秒预测期内的位置峰值判断是否到达标记线。对单次查询，允许从零到六倍物重的力。搜索的下界按训练范围收紧到 0.075 倍物重。

`critical_force` 使用 Python 对倾倒判断进行 12 次二分。`plan` 以 A 的触线估计为下界、B 的倾倒估计为上界，取中点并复查。值域不合法时拒绝调用。搜索未能构造有效区间或复查失败时返回 `valid=False` 和数值占位符 0。调用者必须先检查有效性。单调性和判断正确性没有普遍保证。该示例仅用于铰接刚体模拟，不能直接用于现实设备。

## 声音

```python
import numpy as np

samples = np.zeros((1, 19440), dtype=np.float32)
features = registry.call("sound.encode", {"samples": samples})
flags = registry.call("sound.classify", features)
print(flags)
```

`samples` 为 float32[B,19440]，每行对应 16 kHz 单声道的 1.215 秒输入。Python DSP 处理包括去直流、RMS 归一化、400 点 Hann 窗、160 点跳步、512 点实 FFT 和 64 通道对数滤波器组。输出为 float32[B,120,64]，语义为 `sound.tokens.v1`。该端口可直接连到时序模型的 `tokens` 输入。

声音检查点包含一个门控时序计算子图。它针对通道故障给出重复区段 `repeat` 和限带 `bandlimit` 两个判断，`program` 表示二者同时为真。三个输出均为 bool[B]。单一演示片段无法证明模型对任意音频或真实故障的泛化能力。

## 专用 C99 后端

在项目根目录执行以下命令。生成的单头文件内嵌两个已选定的动力学模型。编译后的程序不依赖 Python 或 NumPy。

```sh
python -m nfunc.models.c99 --reach A --tip B --out examples/native/nfunc.h
gcc -std=c99 -O2 examples/native/demo.c -lm -o hinge_demo
```

改用其他组合时，将两个参数分别设为 A 或 B。此后端限于随附的动力学结构及搜索算法，不会将用户任意程序、声音模型或通用 NFunc 计算图生成 C 代码。`nf_plan_checked` 与 `nf_critical_force_checked` 返回结构体，包含 `force` 和 `valid`。旧式 `nf_plan` 与 `nf_critical_force` 无解时返回 NaN。单步判断 `nf_tip` 与 `nf_touch` 返回 0、1 或非法输入标记 -1。C 输入必须是长度为 6 的 double 数组。编译器不可用时，测试套件将明确跳过原生编译测试。

## 可复核性与数据边界

```sh
python -m unittest discover -s tests -p "test_models*.py" -v
```

* 动力学两份检查点在原 768 个输入上各有 768 个布尔输出与原分支一致，各有 767 个与仿真器一致。默认原生组合复核 768 次判断和 384 个物体的两组推力结果。无解的掩码按相等判定，力值绝对容差为 0.000001 N。
* 声音迁移在原本地归档的 1,920 条测试特征上复核。重复、限带和联合判断三个端口各有 1,920 次与原 PyTorch 实现一致。这是实现一致性记录，未评价真实故障的识别准确率。
* 发行包附模型数组、合成动力学夹具和生成式声音测试。包内没有原语音和原声音测试特征。模型权重的发布权限应由项目所有者在分发前确认。包内 `nfunc/models/data/manifest.json` 记录来源校验值和各数组包的 SHA-256。加载器拒绝内容变化，不使用可执行 pickle。
* 仅持有可信本地研究归档且已安装 PyTorch 与本包时，可用 `python examples/native/verify_sound.py phase2-results.zip` 复核声音输出。使用 `python examples/native/prepare_weights.py path/to/v0/bundle phase2-results.zip path/to/new_data` 可将两个原始来源的参数导出为 NumPy 文件。选用空输出目录。该脚本不生成 C 模板，模板随源码单独维护。
