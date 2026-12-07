# VideoCaptioner Intel Arc / AI Boost NPU v12

v12 修复了 GPU fp16 精度提示的映射问题，并针对 **Arrow Lake-H 正式版**调整了
NPU 分片策略和长时间运行的缓存机制。

- 版本：`v1.4.3-intel.12`（安装包 v12）
- 日期：2026-12-07
- 安装包：`VideoCaptioner-IntelArc-Setup-v12.exe`，259.9 MB
  （272,566,065 字节）
- SHA-256：`699998e7b36fb54f1108d99d7fb81590386c4e2fad2c60d1fdb8c72fe20f21e0`
- Python 包：`1.4.4.dev18+ga7195610a`

> **测试样品说明**：NPU/GPU 的 QS 历史问题来自 **Intel Core Ultra 7 155H QS
> （QDF `Q3TD`）**；v12 的 240 秒分片和复位机制额外在 **零售版 Core Ultra 9
> 285H（Arrow Lake-H）**上验证。QS 与正式版的硅片/固件/驱动不同，结论不能
> 直接互相推广。

> 历史版本差异见 [README-IntelArc.md 第 2.2 节](https://github.com/liu-nexotic/VideoCaptioner/blob/feat/intel-arc-openvino/README-IntelArc.md)。

## 本版变化

### 1. 修复 GPU `INFERENCE_PRECISION_HINT` 的 fp16 映射

v11 在显式设置：

```text
VIDEOCAPTIONER_OPENVINO_GPU_PRECISION=fp16
```

时会把 `fp16` 直接传给 OpenVINO，而 OpenVINO 2026.4.1 只接受：

```text
Supported values: { f16, f32, dynamic }
```

导致 GPU 编译直接失败：

```text
Invalid value: fp16 for property: INFERENCE_PRECISION_HINT
```

v12 将 `fp16` / `f16` 统一映射为 OpenVINO 的 `f16`：

- iGPU 默认仍是 `f32`；
- 独显默认仍不强制 hint；
- 显式 `fp16` / `f16` 现在可以正常编译。

实测：Arc 140T iGPU + `f16` + 21.6 秒音频，`2.5 s`（`8.7x`），正常保存 SRT。

### 2. Arrow Lake-H 识别与 240 秒 NPU 分片

Core Ultra 200H（285H / 265H / 245H / 225H）的 NPU 仍使用 PCI `DEV_7D1D`，
和 Meteor Lake 相同；仅靠 PCI 表会把 285H 误判成 Meteor Lake，继续用 60 秒分片。

v12 改为结合 **CPU 型号**识别 Arrow Lake-H：

- `npu_generation()` 在 285H 上返回 `arrow_lake`；
- NPU 硬件标签显示 Arrow Lake，而不是 Meteor Lake；
- **Arrow Lake-H 使用 240 秒分片**；
- Lunar Lake 保持 240 秒；
- Meteor Lake / Panther Lake / 未知世代保持 60 秒；
- `VIDEOCAPTIONER_NPU_CHUNK_SECONDS` 仍可覆盖。

实测（零售版 285H，22:20 视频，`large-v3-turbo` int8）：

| 分块 | 块数 | 耗时 | 倍速 | 结果 |
| --- | --- | --- | --- | --- |
| 240 s | 6 | 108.8 s | **12.3x** | 完成，无 `KV-Cache` 错误 |
| 60 s（强制） | 23 | 133.1 s | 10.1x | 完成，无 `KV-Cache` 错误 |

### 3. NPU 长时间运行的 KV cache 复位机制

155H QS 的历史日志在 60 秒分块 **chunk 17/24** 出现：

```text
KV-Cache is full.
```

随后回退 CPU。v12 为长 NPU 任务增加周期性的 pipeline 重建：

- 默认每 **12 个 chunk** 重建一次 NPU pipeline，清理插件内部 KV cache；
- 重建使用磁盘上的 `.blob` 缓存，通常只需数秒；
- `VIDEOCAPTIONER_NPU_RESET_CHUNKS=0` 可关闭；
- 该值可设置为其它正整数。

强制 60 秒分块测试中，日志确认在 chunk 13 前重建：

```text
Chunk 12/23 done in 6.4s: 60.0s audio, 9.4x realtime
Rebuilding NPU pipeline before chunk 13/23 to clear the KV cache
Transcribing chunk 13/23 (720.0s - 780.0s)
...
Transcription finished: 1340.1s audio in 133.1s (10.1x realtime)
```

### 4. GPU / CPU 回归

在同一台 285H 上：

- Arc 140T iGPU（int8 + f32）：6 块 240 秒，`217.1 s`，`6.2x`；
- CPU（int8）：6 块 240 秒，`211.1 s`，`6.3x`；
- NPU（240 秒）：`108.4 s`，`12.4x`；
- 155H QS 的 iGPU fp16 `0xc0000409` 和 int8 `CL_OUT_OF_HOST_MEMORY` **未复现**。

## 升级说明

1. 运行 `VideoCaptioner-IntelArc-Setup-v12.exe` 覆盖安装；
2. 保留 `%LOCALAPPDATA%\VideoCaptioner\models\openvino\.cache`，不要删除
   `.blob` / `.cl_cache`；
3. 旧版会在检查更新时看到 `v1.4.3-intel.12`。

## 已知问题

- NPU 长音频仍可能在某些驱动状态下失败；应用会回退 CPU，不会回退共享核显。
  如果连续失败，先重启应用或做 NPU PnP 复位。
- `large-v3-turbo` 在 NPU 上仍属较重模型；`small` / `base` 更稳。
- Arc 140T iGPU f32 在 large-v3-turbo 上约 6.2x，明显慢于 NPU；长音频优先 NPU，
  GPU/CPU 作为兜底。
- QS 样品的 iGPU/CPU/NPU 历史问题仍保留在文档中；零售版硬件请以实际测试为准。

## 验证

- `tests/test_asr/test_openvino_backend.py`：29 passed；
- 相关 ASR/编码/版本检查：45 passed；
- 本机 v12 安装包覆盖安装：`VERSION=1.4.4`，`BUILD=12`，GUI 启动到事件循环；
- 285H 笔记本安装测试轮：`npu_generation=arrow_lake`、
  `chunk_seconds_for_device("NPU")=240`、`npu_pipeline_reset_chunks()=12`、
  `_gpu_precision_hint("GPU","fp16")=f16`。
