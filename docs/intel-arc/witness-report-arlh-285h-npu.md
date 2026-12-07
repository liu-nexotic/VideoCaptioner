# Intel Core Ultra 9 285H（ARL-H 正式版）NPU `KV-Cache is full` 目击与复测报告

| 项目 | 内容 |
| --- | --- |
| 报告编号 | `VC-INTEL-ARLH-285H-NPU-001` |
| 报告版本 | 1.0 |
| 整理日期 | 2026-12-07 |
| 机器 | LENOVO 21TU，Intel Core Ultra 9 285H **正式版** |
| 内存 | 31.4 GB |
| iGPU | Intel Arc 140T 16GB，`PCI\VEN_8086&DEV_7D51`，驱动 `32.0.101.9175` |
| NPU | Intel AI Boost 3720，`PCI\VEN_8086&DEV_7D1D`，驱动 `32.0.100.5600` |
| OS | Windows 11 专业版 `10.0.26300` |
| OpenVINO | `2026.4.1-22982`，可见设备 `CPU, GPU, NPU` |
| 应用 | VideoCaptioner Intel Arc v11，包版本 `1.4.4.dev7+g4c512e4bd`，`INTEL_BUILD=11` |
| 模型 | `whisper-large-v3-turbo-int8-ov`（int8） |
| 报告性质 | 同一台机器上的历史异常 + 复测记录，不是泛化的硬件结论 |

> 本报告记录的是 **NPU 推理异常**，不是整机崩溃或进程崩溃。应用捕获了异常并回退
> CPU，SRT 正常保存，没有冻屏、没有 WER 蓝屏/看门狗记录。之所以称为“目击”，
> 是因为异常发生在 NPU 插件内部，应用层只能看到异常文本和回退行为。

---

## 1. 结论摘要

- 2026-12-04 的一次长音频 NPU 转录中，NPU 在 **chunk 17/24** 报
  `KV-Cache is full.`，随后回退 CPU；CPU 完成剩余音频，整体 `7.9x`。
- 2026-12-05 再次选择 `intel_npu` 时，应用实际运行在 **CPU**；没有对应的 worker
  日志，判断为 NPU 失败后遗留的不可用状态。
- 2026-12-07 对 NPU 执行 PnP 复位后复测：
  - 21.6 秒短片：NPU `4.1 s`，`5.3x`，正常；
  - 21.97 分钟合成语音：22 个 60 秒块，连续两次完整跑完，均 `11.3x`，**未复现**
    `KV-Cache is full`；
  - 真实 22:20 视频、**240 秒分块**：6 块全部跑完，`108.4 s`，`12.4x`，
    **未报错**、未回退 CPU。
- 因此该异常 **不是“音频超过固定时长必现”**；更像是 NPU 驱动/编译缓存的一种
  遗留状态。PnP 复位可以恢复；240 秒分块在本次真实视频上也没有复现，但不能
  证明根因已消除。

---

## 2. 历史异常：2026-12-04 18:27

### 2.1 测试条件

| 项目 | 值 |
| --- | --- |
| 应用 | v11，`INTEL_BUILD=11` |
| 设备选择 | `intel_npu` |
| 模型 | `large-v3-turbo` int8 |
| 音频 | `1420.0 s`（23:40） |
| 分块 | 60 秒 × 24 |
| NPU 编译缓存 | `%LOCALAPPDATA%\VideoCaptioner\models\openvino\.cache` 已存在 |

### 2.2 失败过程

NPU 前 16 块正常：

```text
Chunk 1/24  done in 4.9s: 60.0s audio, 12.2x realtime
Chunk 2/24  done in 2.9s: 60.0s audio, 21.0x realtime
Chunk 3/24  done in 2.8s: 60.0s audio, 21.6x realtime
Chunk 4/24  done in 6.7s: 60.0s audio,  9.0x realtime
...
Chunk 15/24 done in 5.3s: 60.0s audio, 11.4x realtime
Chunk 16/24 done in 8.1s: 60.0s audio,  7.4x realtime
Transcribing chunk 17/24 (960.0s - 1020.0s)
```

随后出现：

```text
2026-12-04 18:27:29 - openvino_asr - WARNING - NPU inference failed
(Exception from src\inference\src\cpp\infer_request.cpp:246:
Exception from src\plugins\intel_npu\src\plugin\npuw\whisper\whisper_infer_request.cpp:78:
KV-Cache is full.
); falling back to Intel CPU because the integrated GPU shares the display
and can freeze the screen
```

### 2.3 回退结果

```text
Loading OpenVINO model: ...whisper-large-v3-turbo-int8-ov (device: CPU, precision: int8)
Active OpenVINO runtime device: CPU · Intel(R) Core(TM) Ultra 9 285H (int8)
Transcribing chunk 1/6 (0.0s - 240.0s)
...
Transcription finished: 1420.0s audio in 178.8s (7.9x realtime)
```

- NPU 失败只影响本次推理；
- 应用没有退出、没有冻屏；
- 回退 CPU 使用 240 秒分块，`178.8 s` 完成整段，`7.9x`；
- SRT 正常保存。

补充检查 2026-12-01～12-08 的 WER：没有 `Kernel_141` / `Kernel_124`，也没有
蓝屏或 minidump；只有 Windows 的 `RADAR_PRE_LEAK_64` 非崩溃报告（`python.exe` /
`pythonw.exe`），没有导致进程退出。

### 2.4 后续状态

2026-12-05 21:28 的一次任务：

```text
Device: intel_npu
Precision: int8
OpenVINO worker attempt 1/2 (device=intel_npu, precision=int8, hint=auto)
OpenVINO active runtime device: CPU · Intel(R) Core(TM) Ultra 9 285H (int8)
```

这次日志中 **没有** 新的 worker 日志，说明 NPU 侧没有正常启动；应用直接用了 CPU。
这符合“NPU 在失败后处于不可用/未复位状态”的判断。

---

## 3. 复测：2026-12-07

### 3.1 复位 NPU

使用 PnP 复位清掉可能的遗留状态：

```powershell
$npu = Get-PnpDevice | Where-Object { $_.FriendlyName -eq "Intel(R) AI Boost" }
Disable-PnpDevice -InstanceId $npu.InstanceId -Confirm:$false
Enable-PnpDevice  -InstanceId $npu.InstanceId -Confirm:$false
```

复位后：

```text
NPU status = OK
devices = CPU,GPU,NPU
NPU = Intel(R) AI Boost
```

### 3.2 短片 NPU 基线

| 项目 | 值 |
| --- | --- |
| 音频 | 21.6 s 英文 TTS |
| 设备 | NPU，int8 |
| 分块 | 1 × 60 s |
| 结果 | `4.1 s`，`5.3x` |
| SRT | 411 字节 |

日志：

```text
Loading OpenVINO model: ...whisper-large-v3-turbo-int8-ov (device: NPU, precision: int8)
Active OpenVINO runtime device: NPU · Intel(R) AI Boost (int8)
Chunk 1/1 done in 4.1s: 21.6s audio, 5.3x realtime
```

### 3.3 长音频复测

为了在不依赖原始播客文件的情况下覆盖 chunk 17 附近，使用 21.6 秒英文 TTS
重复 61 次，生成 `1317.9 s`（21.97 分钟）16 kHz 单声道 WAV。

| 轮次 | 音频 | 分块 | 结果 | 耗时 | 倍速 |
| --- | --- | --- | --- | --- | --- |
| 第 1 次 | 1317.9 s | 60 s × 22 | 全部完成 | 116.4 s | **11.3x** |
| 第 2 次 | 1317.9 s | 60 s × 22 | 全部完成 | 116.2 s | **11.3x** |

两次都跑过 chunk 17：

```text
Chunk 16/22 done in 5.3s: 60.0s audio, 11.4x realtime
Chunk 17/22 done in 5.3s: 60.0s audio, 11.3x realtime
Chunk 18/22 done in 5.2s: 60.0s audio, 11.5x realtime
...
Transcription finished: 1317.9s audio in 116.4s (11.3x realtime)
```

未出现 `KV-Cache is full`，SRT 25,371 字节，正常保存。

### 3.4 240 秒分块：真实 22:20 视频

2026-12-07 20:09，用真实视频 `test.mp4`（22:20.13，1920×1080，AAC 48 kHz
立体声）测试 NPU 在 **240 秒分块** 下的表现：

- 用本机 ffmpeg 提取 16 kHz 单声道 WAV（41.9 MB）；
- 设置 `VIDEOCAPTIONER_NPU_CHUNK_SECONDS=240`；
- 设备 `intel_npu`，模型 `large-v3-turbo` int8，语言 `en`；
- 共 6 块：5 × 240 s + 1 × 140.1 s。

结果：

| 块 | 音频 | 耗时 | 倍速 |
| --- | --- | --- | --- |
| 1/6 | 240.0 s | 20.4 s | 11.8x |
| 2/6 | 240.0 s | 20.7 s | 11.6x |
| 3/6 | 240.0 s | 20.8 s | 11.6x |
| 4/6 | 240.0 s | 18.4 s | 13.0x |
| 5/6 | 240.0 s | 20.1 s | 12.0x |
| 6/6 | 140.1 s | 8.0 s | 17.5x |
| **合计** | **1340.1 s** | **108.4 s** | **12.4x** |

- **没有** `KV-Cache is full`；
- **没有**回退 CPU；
- SRT 35,686 字节，正常保存；
- 这是真实视频音频，比 3.3 节的重复 TTS 更接近实际使用。

对比历史失败：60 秒分块在第 17/24 块失败；240 秒分块只有 6 次 generate 调用，
本次全部通过。说明 `KV-Cache is full` 与 **调用次数/运行状态** 相关，而不只是
音频总时长。

### 3.5 复测结论

- **未复现**历史异常；
- 同一台机器、同一模型、同一 NPU，复位后：
  - 60 秒分块连续两次 22 分钟通过；
  - 240 秒分块在真实 22:20 视频上 6 块全部通过，`12.4x`；
- 说明异常与 **NPU 驱动/编译缓存的运行状态** 相关，而不是“到了 chunk 17 必现”；
- 也不能据此认为问题已修复：原始 1420 秒播客音频与本次视频音频不同，且历史异常
  只在特定状态下出现；
- 240 秒分块是一个值得继续验证的方向：如果能用更多真实视频重复通过，可考虑对
  ARL-H 正式版放宽 240 秒；155H QS 仍应保持 60 秒。

> 注意：3.3 节长音频是 21.6 秒 TTS 重复 61 次，语音内容和停顿模式比原始播客更单一；
> 3.4 节是真实视频，但不能替代原始 1420 秒播客文件。

---

## 4. 与 155H QS 的 `DEVICE_LOST` 的区别

| 项目 | 155H QS（Meteor Lake） | 285H 正式版（ARL-H） |
| --- | --- | --- |
| 代表错误 | `ZE_RESULT_ERROR_DEVICE_LOST` | `KV-Cache is full.` |
| 发生位置 | Level Zero / NPU KMD 看门狗 | NPU Whisper 插件内部 |
| 系统影响 | 曾有 WER `Kernel_141` | 未观察到 WER / 冻屏 |
| 应用行为 | 回退 CPU，从 0 重跑 | 回退 CPU，从 0 重跑 |
| 复测 | 60 秒分块仍可能在 chunk 15 左右失败 | 60 秒 22 块 ×2、240 秒 6 块均通过 |

两者都不是普通 Python 异常，应用只能捕获后切换设备。

---

## 5. 影响与当前处置

| 场景 | 影响 |
| --- | --- |
| NPU 长音频 | 可能在 16–17 分钟后失败，整体回退 CPU；不会丢数据 |
| CPU 回退 | 1420 秒音频 `178.8 s`，`7.9x`；仍可接受 |
| NPU 短片 | 正常，21.6 秒 `5.3x`；长合成音频 `11.3x` |
| 后续 NPU 请求 | 失败后可能继续使用 CPU，直到应用重启/PnP 复位 |

当前应用策略是正确的：**NPU 失败回退 CPU，不回退共享 iGPU**，避免核显冻屏风险。

---

## 6. 建议

1. **长音频测试前先复位 NPU**（或重启应用/系统），避免继承上一次失败状态。
2. 如果 NPU 再次出现 `KV-Cache is full`：
   - 记录发生时的 chunk 序号、音频时长、是否刚跑过其他 NPU/GPU 任务；
   - 保留 `%LOCALAPPDATA%\VideoCaptioner\models\openvino\.cache` 里的 `.blob`；
   - 尝试 PnP 复位后再跑同一文件，判断是否状态相关。
3. 代码侧可评估：
   - 每 N 个 chunk 重建 NPU pipeline 或显式清理 KV cache；
   - 长音频默认使用 CPU / Arc 140T（f32），NPU 仅用于短片；
   - NPU 失败后记录更明确的回退原因，避免 12-05 那种“选了 NPU 实际跑 CPU”但日志不完整；
   - ARL-H 正式版可继续用真实视频验证 240 秒分块；如果多个文件都能稳定通过，
     可考虑对 ARL-H 放宽到 240 秒，155H QS 仍保持 60 秒。
4. 不要删除 3.58 GB 的 `.cache`、42 个 `.cl_cache` 和 6 个 `.blob`；这些是本机
   Arc 140T/NPU 的有效编译产物。

---

## 7. 证据文件

本目录下保存了原始日志：

- [`evidence/arlh-285h-npu/2026-12-04-openvino_worker.txt`](evidence/arlh-285h-npu/2026-12-04-openvino_worker.txt)：
  历史 NPU 失败与 CPU 回退；
- [`evidence/arlh-285h-npu/2026-12-05-app.txt`](evidence/arlh-285h-npu/2026-12-05-app.txt)：
  12-05 选择 NPU 但实际 CPU；
- [`evidence/arlh-285h-npu/2026-12-07-npu-short.err.txt`](evidence/arlh-285h-npu/2026-12-07-npu-short.err.txt)：
  复位后 21.6 秒 NPU 基线；
- [`evidence/arlh-285h-npu/2026-12-07-npu-long-1.err.txt`](evidence/arlh-285h-npu/2026-12-07-npu-long-1.err.txt)、
  [`2026-12-07-npu-long-2.err.txt`](evidence/arlh-285h-npu/2026-12-07-npu-long-2.err.txt)：
  两次 21.97 分钟复测；
- [`evidence/arlh-285h-npu/2026-12-07-npu-240s.err.txt`](evidence/arlh-285h-npu/2026-12-07-npu-240s.err.txt)、
  [`2026-12-07-npu-240s.out.txt`](evidence/arlh-285h-npu/2026-12-07-npu-240s.out.txt)：
  真实 22:20 视频、240 秒分块、6 块全部通过。

复测命令（在笔记本上，使用安装版 runtime）：

```powershell
$rt = "$env:LOCALAPPDATA\VideoCaptioner-IntelArc\runtime\python.exe"
$worker = "$env:LOCALAPPDATA\VideoCaptioner-IntelArc\runtime\Lib\site-packages\videocaptioner\core\asr\openvino_worker.py"
& $rt $worker `
  --audio C:\Users\Public\Documents\npu_test_20min.wav `
  --model large-v3-turbo `
  --model-dir "$env:LOCALAPPDATA\VideoCaptioner\models" `
  --device intel_npu --precision int8 --language en `
  --output C:\Users\Public\Documents\npu_long.srt
```

240 秒分块复测（真实视频）：

```powershell
$env:VIDEOCAPTIONER_NPU_CHUNK_SECONDS = "240"
& $rt $worker `
  --audio C:\Users\Public\Documents\test_16k.wav `
  --model large-v3-turbo `
  --model-dir "$env:LOCALAPPDATA\VideoCaptioner\models" `
  --device intel_npu --precision int8 --language en `
  --output C:\Users\Public\Documents\test_npu_240.srt
```

---

## 8. 声明

- 本报告来自一台 **零售版 Core Ultra 9 285H** 笔记本，不是 QS 工程样品；
- 历史异常有应用日志直接证据，复测未复现；
- 合成语音不能完全替代原始播客，因此“未复现”不等于“已修复”；
- 不涉及 BIOS 更新；NPU/GPU 驱动版本已在文首记录。
