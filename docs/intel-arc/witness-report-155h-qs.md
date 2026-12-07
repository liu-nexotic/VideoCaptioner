# Intel Core Ultra 7 155H QS（QDF Q3TD）异常目击报告

| 项目 | 内容 |
| --- | --- |
| 报告编号 | `VC-INTEL-155H-QS-001` |
| 报告版本 | 1.0 |
| 整理日期 | 2026-12-07 |
| 观察对象 | Intel Core Ultra 7 155H **QS 工程样品**，QDF `Q3TD` |
| 观察平台 | Lenovo ThinkBook 13x G4 IMH (21KR)，32 GB |
| 观察者 | VideoCaptioner Intel Arc 分支维护者 |
| 报告性质 | 工程样品上的现场观察与日志归档，**不是零售硬件的普遍结论** |
| 相关文档 | [`test-report.md`](test-report.md)、[`test-log-2026-11-27.md`](test-log-2026-11-27.md) |

> **样品声明**
>
> 本机为 **QS（Quality Sample，质量验证样品）**，CPU QDF 为 `Q3TD`，不是零售正式版。
> QS 样品的硅片步进、固件、驱动兼容性与量产机可能存在差异。本报告中的 iGPU
> `0xc0000409`、NPU `DEVICE_LOST`、整机硬挂等现象 **仅代表这一台样品**，不应直接
> 推广为 Meteor Lake 或 Intel Arc / AI Boost 的普遍缺陷。欢迎零售版硬件用户提供对照
> 数据。
>
> 该机为工程样品，**全程未更新 BIOS**，后续也不应通过常规渠道更新 BIOS。

---

## 1. 结论摘要

在该样品上，OpenVINO 2026.4.1 的本地 Whisper 转录暴露了四类原生层异常：

1. **iGPU（Arc Graphics，`DEV_7D55`）图形编译器 / OpenCL 内核问题**
   - 默认 fp16 计算的 Whisper encoder 推理会让进程 `abort()`（BEX64 / `0xc0000409`）；
   - 清理 `.cl_cache` 后，int8 路径重新编译 OpenCL 内核时报
     `CL_OUT_OF_HOST_MEMORY`（`clBuildProgram` 返回 `-6`），随后同样 fail-fast。
   - 同一台机器上 **f32 计算完全正常**，因此应用对核显强制 `f32`。

2. **NPU（AI Boost 3720，`DEV_7D1D`）驱动看门狗复位（TDR）**
   - 长音频推理会间歇出现 `ZE_RESULT_ERROR_DEVICE_LOST`（`0x70000001`）；
   - Windows WER 记录 `LiveKernelEvent 0x141`，bucket 固定为
     `LKD_0x141_Tdr:6_IMAGE_npu_kmd.sys`；
   - 曾在 NPU 测试期间发生 1 次整机硬挂（`Kernel-Power 41`，无 dump）。

3. **NPU 失败后不能原地恢复**
   - `DEVICE_LOST` 后在同一进程内重建 pipeline 会挂住；
   - 只有 PnP 复位 NPU 或重启系统才能恢复。

4. **QSV 探测导致显示硬冻**
   - GUI 启动阶段枚举 QSV 适配器时，共享 iGPU 媒体驱动初始化让整屏冻结；
   - 该样品上发生 2 次，只能强制断电；
   - 应用已改为启动阶段只列显示适配器，实际 QSV 探测推迟到合成时。

应用侧目前的规避策略是：核显只用 f32；NPU 使用 60 秒分块并限制
`max_new_tokens`；NPU 失败后回退 **CPU**（不回退共享核显）；保留 NPU 编译缓存；
GUI 启动阶段不初始化 QSV。

---

## 2. 样品与测试环境

### 2.1 硬件

| 项目 | 观察值 |
| --- | --- |
| 机型 | Lenovo ThinkBook 13x G4 IMH (21KR) |
| CPU | Intel Core Ultra 7 155H，**QS / QDF `Q3TD`**，16 核 22 线程 |
| 内存 | 32 GB |
| iGPU | Intel Arc Graphics，`PCI\VEN_8086&DEV_7D55`，共享系统内存 |
| iGPU 驱动 | `32.0.101.9175`（2026-11-04，WHQL，`oem69.inf`） |
| NPU | Intel AI Boost 3720，`PCI\VEN_8086&DEV_7D1D` |
| NPU 驱动 | `32.0.100.5600`（2026-11-02，WHQL，`oem31.inf`） |
| NPU compiler | `524293` |
| BIOS | `LENOVO MTCN22WW.T05.SITBox8400`（2023-09-05，**未更新**） |
| OS | Windows 11 `10.0.26300` |
| OpenVINO | `2026.4.1-22982` |
| OpenVINO GenAI | `2026.4.1.0` |
| Python | 3.11.9（便携运行时） |

> 早期 2026-11-26 的归档中有一处把 iGPU 记作 `DEV_7D03`；后续系统枚举、
> README 与 11-27 测试记录均为 `DEV_7D55`。本报告以 **`7D55`** 为准。

### 2.2 电源与散热

测试期间为 AC 供电、电池约 99%、Windows 平衡模式、处理器上限 100%，无降频，
热区约 27 °C。可排除电源策略和温度墙导致的性能限制。

### 2.3 软件与模型

- 模型：`whisper-large-v3-turbo-int8-ov`（int8），部分用例使用 fp16 模型；
- 推理全部在独立子进程 `openvino_worker.py` 中执行，主界面不加载 OpenVINO DLL；
- 缓存目录：`%LOCALAPPDATA%\VideoCaptioner\models\openvino\.cache`；
- 冷缓存用例会清空 `.cache` / `.cl_cache`，热缓存用例直接复用；
- 每个用例单独进程、单独日志，原生崩溃不会带走 GUI。

### 2.4 证据等级

| 等级 | 含义 |
| --- | --- |
| **A** | Windows 事件日志、WER、进程退出码等系统级直接证据 |
| **B** | 应用 / worker 日志中记录的错误码与时间戳 |
| **C** | 最小复现实验或对照实验得出的判断，仍属推断 |

---

## 3. 异常事件总表

| ID | 子系统 | 代表时间 | 现象 | 关键证据 | 等级 |
| --- | --- | --- | --- | --- | --- |
| **G1** | iGPU | 2026-11-26 | fp16 计算下 encoder 推理进程 abort | BEX64 `0xc0000409`，`ucrtbase.dll` | A |
| **G2** | iGPU | 2026-11-27 | int8 内核重编译失败并 fail-fast | `CL_OUT_OF_HOST_MEMORY`，`clBuildProgram -6` | B |
| **Q1** | 显示 / 媒体 | 2026-11-27 | GUI 启动探测 QSV 导致整屏硬冻 2 次 | 启动日志停在页面构造；需强制断电 | B |
| **N1** | NPU | 2026-11-26 / 11-27 | 长音频推理 `DEVICE_LOST` | `ZE_RESULT_ERROR_DEVICE_LOST 0x70000001` | B |
| **N2** | NPU | 2026-11-26 / 11-27 | 驱动看门狗 TDR，共 14 次 | WER `Kernel_141`，`npu_kmd.sys` | A |
| **N3** | 平台 | 2026-11-26 19:51:41 | NPU 测试期间整机硬挂 | `Kernel-Power 41`，无 dump | A |
| **N4** | 平台 | 2026-11-26 13:41 | CPU / 平台侧 PMC crashlog | WER `Kernel_124`，`GenuineIntel.sys` | A |
| **N5** | NPU | 2026-11-26 | 冷缓存首次编译约 585 s | `PIPE_OK 584.9 s`，单核 94% | B |
| **N6** | NPU | 2026-11-26 | 不限制 `max_new_tokens` 时跑飞 | 17.9 s 后 `DEVICE_LOST` | B |
| **N7** | NPU | 2026-11-26 | `DEVICE_LOST` 后不能自愈 | 重建 pipeline > 60 s 挂住 | B/C |
| **N8** | NPU | 2026-11-27 | 性能提示 / 多流配置导致 NPU 卡住 | `THROUGHPUT`、`NUM_STREAMS=2` | C |

---

## 4. iGPU：图形编译器与 OpenCL 内核异常

### 4.1 G1 — fp16 计算让进程 `abort()`

**观察到的现象**

GPU 转写时，worker 打印 `Transcribing chunk 1/N` 后直接消失。应用日志里没有
Python ERROR，也没有 `try/except` 能捕获的异常，只有 worker 最后几行 stdout。

**系统证据（A）**

```
EventType   = BEX64
Exception   = 0xc0000409
               (fast-fail 7 = FAST_FAIL_FATAL_APP_EXIT / abort)
FaultModule = ucrtbase.dll (+0xa527e)
LoadedModule:
  openvino_intel_gpu_plugin.dll
  igdrcl64.dll        (Intel GPU OpenCL)
  igc-default64.dll   (Intel Graphics Compiler)
```

同时满足：

- 没有 `Display 4101`；
- 没有 WHEA 记录；
- 没有 minidump。

因此这不是 TDR，而是进程内的 `abort()`。

**最小复现（C）**

对 `whisper-large-v3-turbo-int8-ov` 的 encoder 单独做一次推理：

```python
model = core.read_model("openvino_encoder_model.xml")
model.reshape({model.input(0): [1, 128, 3000]})
compiled = core.compile_model(model, "GPU")
compiled({0: np.zeros((1, 128, 3000), np.float32)})
```

| 配置 | 结果 |
| --- | --- |
| 默认（fp16 计算） | `Fatal Python error: Aborted`（1 秒内） |
| `INFERENCE_PRECISION_HINT=f32` | 成功，3.4 s |

同机对照：

| 用例 | fp16 | f32 |
| --- | --- | --- |
| 最小卷积 `[1,3,64,64]` | 成功 2.4 s | — |
| encoder 编译 | 成功 4.1 s | 成功 5.8 s |
| encoder 推理 | **abort** | 成功 3.4 s |
| decoder 编译 | 成功 3.7 s | — |

**观察结论（C）**

GPU 插件本身可加载，简单卷积和模型编译都能完成；只有 IGC 为 Whisper encoder
生成的 **fp16 计算内核**会让进程 `abort()`。int8 模型和 fp16 模型在默认路径下都会
崩，因此问题跟随的是**计算精度**，不是模型文件精度。

**应用处置**

- 核显自动使用 `INFERENCE_PRECISION_HINT=f32`；
- 独显保持 fp16；
- 环境变量 `VIDEOCAPTIONER_OPENVINO_GPU_PRECISION=f32|fp16` 可覆盖，但该样品上
  改回 fp16 会复现 abort。

### 4.2 G2 — 清理 `.cl_cache` 后 int8 内核无法重编译

**观察到的现象**

不强制 f32 的 int8 / 默认精度路径在 2026-11-27 出现：

```
CL_OUT_OF_HOST_MEMORY
clBuildProgram error code -6
```

随后进程以 `0xc0000409`（`ucrtbase.dll`）退出。系统内存充足（31.6 GB，空闲约
19 GB），不是普通的系统 OOM。

**对照实验（C）**

| 条件 | 结果 |
| --- | --- |
| 应用缓存 | 崩溃 |
| 全新缓存 | 崩溃 |
| 不带 `CACHE_DIR` 的独立脚本 | 崩溃 |
| 同一机器、同一模型、f32 计算 | 正常 |

**历史依赖（B/C）**

- 2026-11-26，v5（未强制 f32）曾完整跑完 int8 GPU：6 个 240 s 分块并保存 SRT；
- 2026-11-27 为排查 `CL_OUT_OF_HOST_MEMORY`，清理了
  `models\openvino\.cache`（约 6.8 GB）和 48 个 `.cl_cache`；
- 清理后 int8 内核需要重新编译，而当前驱动 / IGC 状态下重编译失败并崩溃；
- 重新编译 f32 内核可以成功，所以只有 f32 路径恢复。

**模型本身的排查（C）**

解包旧版 v7 安装包（902.5 MB）后确认：

- 安装包内的 int8 模型与笔记本现有模型逐文件 SHA-256 **完全一致**；
- 安装包内没有 fp16 模型，也没有 `.cl_cache` / `.blob`；
- 因此问题不在模型文件，而在**已编译的 OpenCL 内核缓存**。

**应用处置**

- 核显固定 f32；
- 不建议删除 `models\openvino\.cache`，尤其 `.cl_cache`；
- 如必须实验 int8：完全关机 → 清洁安装同版本显卡驱动 `32.0.101.9175` →
  使用独立临时缓存 + 60 秒短片测试；仍失败则放弃该路径。

### 4.3 Q1 — GUI 启动时探测 QSV，导致整屏硬冻（2 次）

**观察到的现象（B）**

- 打开/构造「编码设备」设置卡时，程序会运行一次 ffmpeg，并指定 D3D11/QSV
  硬件设备来枚举适配器；
- 在该样品上，这一步会初始化共享 iGPU 的媒体驱动，导致整屏冻结；
- 共发生 **2 次**，鼠标、键盘均无响应，只能强制断电；
- 当时尚无分阶段启动日志，无法确认卡死前的最后一步；该问题之后才加入
  `UI startup: ...` 阶段日志，用于下次定位。

**背景**

该问题在 v10 之前通过提交 `49f12e1` 修复。修复前后行为：

| 阶段 | 行为 |
| --- | --- |
| 旧版 | 构建设置页时立即用 ffmpeg + QSV 枚举，触发媒体驱动初始化 |
| v10+ | 启动阶段只枚举显示适配器；QSV 设备索引推迟到实际合成为止 |

**判断（C）**

这是共享 iGPU 媒体驱动 / QSV 初始化与该 QS 样品显示路径的交互问题，不是转录
推理本身的错误。应用侧的规避是**不在 GUI 启动阶段初始化 QSV**，并增加启动阶段
日志，便于下次定位卡在哪一步。

---

## 5. NPU：看门狗复位、整机硬挂与恢复问题

### 5.1 N1 — 长音频推理间歇 `DEVICE_LOST`

**观察到的现象**

NPU 在 23:18（1398.9 s）音频上使用 60 秒分块：

- chunk 1–14 正常，约 `9.2–10.6 s/60 s`，约 **6.0x**；
- 2026-11-27 `23:10:20`，在 **chunk 15/24** 发生 `DEVICE_LOST`；
- 应用按设计回退 Intel CPU，从 0 重跑完整音频，`210.4 s`，`6.6x`；
- 本次没有冻屏、没有死机。

**错误原文（B）**

```
L0 zeFenceHostSynchronize result:
ZE_RESULT_ERROR_DEVICE_LOST, code 0x70000001
- device hung, reset, was removed, or driver update occurred
```

OpenVINO 侧位置：

```
zero_wrappers.cpp:382
```

**更早的一次（2026-11-26 20:32:42）**

```
20:28:49  NPU 加载 large-v3-turbo int8
          CPU 分句：353 utterances / 1398.9 s
          第 1 句语言检测成功：<|en|>
20:32:42  L0 zeFenceHostSynchronize → ZE_RESULT_ERROR_DEVICE_LOST (0x70000001)
20:32:45  WER Kernel_141  LKD_0x141_Tdr:6_IMAGE_npu_kmd.sys
```

**分块长度的影响（B/C）**

| 分块 | 结果 |
| --- | --- |
| 240 s（v6–v9） | 长音频更容易触发 `DEVICE_LOST`，失败时间更早 |
| 60 s（v10+） | 失败被推迟到 chunk 15/24 左右，但**没有消除** |
| 30 s / 60 s 短片 | 多次运行可成功 |
| 3 s 片段连续 300 次 | 300/300 成功 |

**判断（C）**

`DEVICE_LOST` 与 **连续推理时长 / 累计工作量**相关，不是每次必现。60 秒分块降低了
触发概率，但 `large-v3-turbo` 在整集长音频上仍可能失败。

### 5.2 N2 — WER `Kernel_141`，bucket 固定为 `npu_kmd.sys`

**系统证据（A）**

`C:\ProgramData\Microsoft\Windows\WER` 中 `LiveKernelEvent 0x141` 共 **14 次**，
bucket 全部为：

```
LKD_0x141_Tdr:6_IMAGE_npu_kmd.sys
```

记录到的时间包括：

- 2026-11-26 `19:47–22:33`；
- 2026-11-27 `21:28`、`21:54`、`22:24`、`22:36`；
- 2026-11-27 `23:10` 的一次 `DEVICE_LOST` 由 OpenVINO 直接捕获，未重复计入
  WER 的 14 次。

`Kernel_141` 指 Windows 的 **LiveKernelEvent 141**（TDR 类事件），不是蓝屏
BugCheck `0x141`。该 bucket 明确指向 `npu_kmd.sys`，说明复位发生在 NPU 内核模式
驱动路径。

**观察结论（C）**

失败不是 Python 异常，也不是应用层可以捕获的普通错误。应用只能在检测到
`DEVICE_LOST` 后切换设备。

### 5.3 N3 — NPU 测试期间整机硬挂一次

**系统证据（A）**

```
2026-11-26 19:51:41  Kernel-Power 41
bugcheck 字段全 0
无 minidump
```

`Kernel-Power 41` 只表示“上次关机不是正常关机”；这里 bugcheck 字段全 0，说明系统
没有记录到蓝屏码，也没有生成 dump。

**观察描述**

- 发生在 NPU 失败排查期间，紧邻多次 `Kernel_141`；
- 机器直接失去响应，未能生成 dump；
- 重启后系统恢复，NPU 可重新枚举。

**判断（C）**

这是一次**整机级挂起**，与 NPU 驱动复位风暴时间上相邻，但受限于无 dump，无法证明
唯一根因。由于是 QS 样品，不能排除平台 / 固件因素。该事件也是“NPU 失败后不要在同一
会话反复重试”的直接原因之一。

### 5.4 N4 — `Kernel_124` / `GenuineIntel.sys` PMC crashlog

**系统证据（A）**

```
2026-11-26 13:41  Kernel_124
GenuineIntel.sys PMC crashlog
```

**观察描述**

仅记录到 1 次，发生在 NPU 连续测试之前，无法与具体推理用例对应。属于 CPU / 平台侧
记录，未复现，未纳入应用回退逻辑。

### 5.5 N5 — 冷缓存首次编译约 585 秒

**观察到的现象（B）**

清空缓存后第一次创建 NPU pipeline：

```
T=2.5     PIPE_START
PIPE_OK   584.9 s      # 单核约 94% CPU
GEN1_OK   2.6 s
```

- 首次编译：**约 585 秒（近 10 分钟）**；
- 同一缓存再次加载：**约 2.6 秒**；
- 期间进程 CPU 约 94% × 1 核，内存约 1.1–2.1 GB。

后续使用 `HostCompile_Interpreter` 路径时，观察到约 **205 秒（3–4 分钟）** 的首次
编译；重启后缓存命中约 **3.3–3.4 秒**。两次测量相隔数日、编译配置不同，不作为同一
条件下的性能对比。

**判断（C）**

这不是死锁，是 NPU 图编译。UI 上表现为长时间停在“加载模型”。**不要在编译期间强杀
进程**——强杀会让 NPU 进入 `DEVICE_LOST`，后续推理全部失败。

### 5.6 N6 — 不限制 `max_new_tokens` 会跑飞

**对照实验（B/C）**

| 配置 | 结果 |
| --- | --- |
| `return_timestamps=True`，不传 `max_new_tokens` | 17.9 s 后 `DEVICE_LOST` |
| `return_timestamps=True`，`max_new_tokens=448` | 6.1 s 成功 |
| `return_timestamps=False`（旧分句路径） | 逐句 2.2 s，可用 |

加显式上限后，连续 3 次 30 秒用例均成功；240 秒用例 35.0 s 完成、106 段、无截断。

**判断（C）**

不限制解码长度时，生成会越过 Whisper 的 30 秒窗口，触发 NPU 驱动看门狗。显式
`max_new_tokens=448`（Whisper 单窗口上限）可以规避。

### 5.7 N7 — `DEVICE_LOST` 后设备不能自愈

**观察到的现象（B/C）**

- 失败后在原进程内重建 NPU pipeline：**> 60 秒无响应**，相当于挂住；
- `Disable-PnpDevice` / `Enable-PnpDevice` 复位 NPU 后：立即恢复，OpenVINO 重新枚举；
- 重启系统同样可以恢复。

**判断（C）**

应用层无法原地恢复 NPU，只能切换设备；这也解释了为什么“NPU 失败 → 回退 CPU”比
“NPU 失败 → 重建 NPU”更可靠。

**已知可复现触发条件**

1. 推理中途强杀进程 → 设备进入 `DEVICE_LOST`，后续推理全部失败；
2. `return_timestamps=True` 且不限制 `max_new_tokens` → 看门狗复位；
3. 长音频连续推理（即使 60 秒分块）→ 仍可能间歇触发。

### 5.8 N8 — 性能提示 / 多流配置会让 NPU 卡住

**观察描述（C）**

在 Meteor Lake NPU 上尝试以下配置时，生成调用不返回，设备进入不可用状态，需要 PnP
复位或重启：

- `PERFORMANCE_HINT=THROUGHPUT`；
- `NUM_STREAMS=2`。

未记录到独立的错误码，因此仅作为实验性观察，不作为确定缺陷。当前实现不使用这些
配置。

---

## 6. 时间线

| 时间 | 事件 |
| --- | --- |
| 2026-11-26 13:41 | `Kernel_124`，`GenuineIntel.sys` PMC crashlog（1 次） |
| 2026-11-26 19:47–22:33 | `Kernel_141` 集中出现的时段（14 次中的大部分） |
| 2026-11-26 19:47:40 | `Kernel_141`，`npu_kmd.sys` |
| 2026-11-26 19:48:57 | `Kernel_141`，`npu_kmd.sys` |
| 2026-11-26 19:49:30 | `Kernel_141`，`npu_kmd.sys` |
| 2026-11-26 19:51:41 | **整机硬挂**，`Kernel-Power 41`，无 dump |
| 2026-11-26 20:32:42 | NPU `DEVICE_LOST`（`0x70000001`） |
| 2026-11-26 20:32:45 | `Kernel_141`，`npu_kmd.sys` |
| 2026-11-27 21:28 / 21:54 / 22:24 / 22:36 | `Kernel_141`，`npu_kmd.sys` |
| 2026-11-27 23:10:20 | 60 s 分块第 15/24 块 `DEVICE_LOST`，回退 CPU 完成 |
| 2026-11-27（清理 `.cl_cache` 后） | iGPU int8 出现 `CL_OUT_OF_HOST_MEMORY` + `0xc0000409` |
| 2026-11-27（v10 前） | GUI 启动探测 QSV 导致显示硬冻 2 次，提交 `49f12e1` 后改为合成时探测 |

`Kernel_141` 总计 **14 次**，bucket 均为 `LKD_0x141_Tdr:6_IMAGE_npu_kmd.sys`。

---

## 7. 对使用者的影响

| 场景 | 影响 |
| --- | --- |
| iGPU 使用默认精度 / int8 | 进程直接 abort，无法靠重试恢复；界面只能看到 worker 消失 |
| iGPU 清理过 `.cl_cache` | int8 内核无法重编译；只能改用 f32 |
| NPU 长音频 | 可能 `DEVICE_LOST`；回退 CPU 会从 0 重跑，总耗时约翻倍 |
| NPU 编译期间强杀 | 设备进入坏状态，需要 PnP 复位或重启 |
| NPU 反复重试 | 可能叠加驱动复位，最严重时整机硬挂（本样品 1 次） |
| GUI 启动 / 打开编码设置 | 旧版会在 QSV 探测时整屏硬冻（本样品 2 次）；v10+ 已规避 |
| 全流程稳定性 | CPU（7.0x）与 iGPU f32（7.0x）在该样品上最稳定 |

---

## 8. 已实施的规避与缓解

| 措施 | 说明 |
| --- | --- |
| 核显强制 f32 | 检测到 `(iGPU)` 时设置 `INFERENCE_PRECISION_HINT=f32`；独显保持 fp16 |
| 保留编译缓存 | 不随安装包删除 `.cache` / `.cl_cache`；文档明确提示不要清理 |
| NPU 60 s 分块 | 降低长音频触发看门狗的概率；Lunar Lake 另行评估 240 s |
| `max_new_tokens=448` | 限制单窗口解码长度，避免越过 30 秒窗口 |
| NPU 编译心跳 | 每 10 秒输出日志，避免“加载模型”看起来像卡死 |
| NPU 失败回退 CPU | 纯核显机器不回退共享 iGPU，避免黑屏 / 冻屏风险 |
| 失败后不原地重建 | 同一会话不反复重试 NPU；提示重启或 PnP 复位 |
| 独立 worker 进程 | OpenVINO 不进入 GUI 进程；原生 abort 不会带走主界面 |
| 转录结果不缓存 | 每次重新识别，避免旧缓存掩盖设备问题 |

复位命令（需要管理员）：

```powershell
Disable-PnpDevice -InstanceId 'PCI\VEN_8086&DEV_7D1D&SUBSYS_380C17AA&REV_04\3&11583659&0&58' -Confirm:$false
Enable-PnpDevice  -InstanceId 'PCI\VEN_8086&DEV_7D1D&SUBSYS_380C17AA&REV_04\3&11583659&0&58' -Confirm:$false
```

---

## 9. 给平台 / 驱动分析的建议

以下仅是观察者建议，不代表已经定位根因：

1. **iGPU fp16 abort**
   - 收集 IGC 编译日志与 OpenCL 内核 dump；
   - 对比零售版 Meteor Lake / Arc Graphics 是否复现；
   - 重点检查 `igc-default64.dll` 为 Whisper encoder 生成的 fp16 内核。

2. **iGPU `CL_OUT_OF_HOST_MEMORY`**
   - 关注 `clBuildProgram` 返回 `-6` 时的实际内存占用与编译中间文件；
   - 对比“有旧 `.cl_cache`”与“完全冷编译”的差异；
   - 该样品在旧缓存存在时可以运行，说明内核本身曾成功生成。

3. **NPU `npu_kmd.sys` TDR**
   - 分析 14 次 `Kernel_141` 的 WER 报告与设备复位原因；
   - 关注长时连续推理、队列深度、驱动内部超时设置；
   - 确认 NPU 固件 / 驱动是否有更新版本可对照（**不要更新 BIOS**）。

4. **整机硬挂**
   - 该次无 dump，建议后续开启 Kernel dump 并保留 WER；
   - 若再次出现，记录当时是否有 NPU 推理、驱动复位或电源事件。

5. **零售硬件对照**
   - 本报告的所有结论仅来自 QS 样品；
   - 需要零售版 155H / 其他 Meteor Lake 机器的 iGPU f32、NPU 长音频数据，
     才能判断哪些是样品问题、哪些是平台共性问题。

---

## 10. 证据与复现入口

### 10.1 系统日志

```text
C:\ProgramData\Microsoft\Windows\WER\ReportArchive\Kernel_141_*
C:\ProgramData\Microsoft\Windows\WER\ReportQueue\Kernel_141_*
```

关注字段：

```text
EventType / BucketId = LKD_0x141_Tdr:6_IMAGE_npu_kmd.sys
```

### 10.2 设备枚举

```powershell
# OpenVINO 设备
runtime\python.exe -c "import openvino as ov; c=ov.Core(); print(c.available_devices); [print(d, c.get_property(d,'FULL_DEVICE_NAME')) for d in c.available_devices]"

# NPU 架构
runtime\python.exe -c "import openvino as ov; c=ov.Core(); print(c.get_property('NPU','DEVICE_ARCHITECTURE'))"
```

### 10.3 相关归档

- [`test-report.md`](test-report.md)：GPU fp16 崩溃、NPU 三个独立问题、性能数据；
- [`test-log-2026-11-27.md`](test-log-2026-11-27.md)：v10 前后 iGPU / NPU / CPU 实测；
- [`../config/intel-arc-gpu.md`](../config/intel-arc-gpu.md)：OpenVINO 适配与故障排查；
- [`release-v10.md`](release-v10.md)、[`release-v11.md`](release-v11.md)：已知问题与规避策略。

---

## 11. 声明

- 本报告是对 **Intel Core Ultra 7 155H QS（QDF `Q3TD`）** 单台样品的观察记录；
- 所有时间戳来自测试时的系统日志、WER 和应用日志，未做事后推测性补全；
- 标注为“判断 / 推断”的内容不是厂商结论，仅用于解释现象和指导规避；
- 该样品为工程样品，**不应更新 BIOS**；
- 欢迎零售版硬件用户提供对照结果，以区分样品问题与平台共性问题。
