# VideoCaptioner Intel Arc / AI Boost NPU v11

v11 合并了两个新的 PR：NPU 按世代选择 chunk 长度，以及合成路径的 ffmpeg
超时/路径转义/时长守卫。安装包仍为瘦包，模型按需下载。

- 版本：`v1.4.3-intel.11`（安装包 v11）
- 日期：2026-11-29
- 安装包：`VideoCaptioner-IntelArc-Setup-v11.exe`，259.9 MB
- SHA-256：`0590c398486184f8f8bb10b52f2c2e54d7e7b081a2825fd54b281240c040fe29`

> **测试样品说明**：性能与问题记录主要来自 **Intel Core Ultra 7 155H QS
> （Quality Sample，质量验证样品）** 笔记本，并非零售正式版。QS 样品的
> iGPU/NPU 硅片步进、固件和驱动兼容性可能与量产机不同，NPU 长音频
> `DEVICE_LOST`、GPU int8 崩溃、CPU 回退等结论 **仅代表该样品**。欢迎正式版
> 硬件用户反馈实际表现。

> 各版本（v6–v11）在安装包、模型分发、iGPU int8/f32、NPU 分块与失败回退上的
> 差异，见 [README-IntelArc.md 第 2.2 节「版本兼容性对照」](https://github.com/liu-nexotic/VideoCaptioner/blob/feat/intel-arc-openvino/README-IntelArc.md)。

## 本版变化

### 1. NPU 按世代选择 chunk 长度（PR #4）

- Lunar Lake（NPU 4000）恢复 **240s** chunk；
- Meteor Lake / Arrow Lake（NPU 3720）、Panther Lake 和未知世代保持 **60s**
  保守值；
- `VIDEOCAPTIONER_NPU_CHUNK_SECONDS` 可强制指定，方便驱动回归时降级；
- `intel_npu_adapters()` 保留 PCI 世代标签，修复裸 `Intel(R) AI Boost`
  FriendlyName 导致世代不可见的问题；硬件描述会显示
  `Intel(R) AI Boost (Lunar Lake NPU)` 等世代信息。

### 2. 合成可靠性（PR #5）

- **ffmpeg 超时**：探测类命令 30s 硬超时；完整合成默认 7200s，可用
  `VIDEOCAPTIONER_FFMPEG_TIMEOUT` 覆盖；超时 kill 进程并抛出明确错误，不再永久
  停在“合成中”。
- **撇号路径**：`ass='...'` / `fontsdir='...'` 内无法转义单引号。含撇号的
  ASS/字体目录会先复制到无撇号的安全缓存（Windows `Public`，POSIX 临时目录）
  再交给 ffmpeg，修复 `C:\Users\O'Brien\...` 一类路径。
- **时长守卫**：`rounded_renderer` 解析不到视频时长（如 fragmented MP4 的
  `Duration: N/A`）时直接报错，不再生成 `-t 0` 的 0 帧空视频。
- 新增真实 ffmpeg 集成测试（`O'Brien` 目录）和 probe 超时测试。

### 3. v10 基础能力

设备按名称合并选择、自动优先 NPU（纯核显机器）、NPU 失败回退 CPU、无 ASR
结果缓存、GUI 启动不再探测 QSV、NPU 编译心跳、每 chunk 实时倍速日志等均在
v11 中保留。

## 实测性能

QS 笔记本（155H，Meteor Lake NPU 60s）：

| 设备 | 23:18 音频 | 倍速 | 结果 |
| --- | --- | --- | --- |
| CPU int8 | 199.2 s | 7.0x | 稳定完成 |
| GPU iGPU + int8 + f32 | 199.1 s | 7.0x | 完成（手动） |
| NPU int8 | 前 14 块约 6.0x | 约 6.0x | 第 15/24 块 `DEVICE_LOST` → CPU 6.6x |

台式机参考（非 QS 笔记本，仅作参考）：

| 设备 | 模型/精度 | 音频 | 倍速 |
| --- | --- | --- | --- |
| CPU 7 251TE | int8 | 整集 1340.1 s | 9.83x |
| CPU 7 251TE | fp16 | 整集 1340.1 s | 5.59x |
| Arc Pro B50 | int8 + fp16 计算 | 整集 1340.1 s | 67.9x |
| Arc Pro B50 | fp16 | 整集 1340.1 s | 51.2x |
| UHD 770 | int8 + f32 | 90 s | 2.12x |
| UHD 770 | fp16 + f32 | 90 s | 1.93x |

UHD 770 全段过慢，只做短片测试；台式机与 QS 笔记本不可直接对比。

## 已知问题

- **NPU（Meteor Lake / 3720）**：`large-v3-turbo` 长音频仍可能间歇
  `DEVICE_LOST`；失败后回退 CPU 并从 0 重跑。建议长音频用 CPU 或 `small`，
  出现 `DEVICE_LOST` 后重启再试。
- **Lunar Lake 240s**：由 PR 作者在 Lunar Lake 机器上验证；QS Meteor Lake
  仍保持 60s。若正式版 Lunar Lake 出现设备丢失，可用环境变量降级。
- **iGPU int8 / 无 f32**：会出现 `CL_OUT_OF_HOST_MEMORY` 或 `0xc0000409`；
  应用对 iGPU 强制 f32。不要删除 `models\openvino\.cache`（尤其 `.cl_cache`）。
- **NPU 首次编译**：新缓存键约 3–4 分钟，之后（含重启）约 3 秒；界面有 10 秒
  心跳。
- **AV1 QSV + medium** 在 iGPU 上较慢，追求速度可改 H.264/HEVC 或更快预设。
- 本机为 QS 工程样品，请勿更新 BIOS。

## 安装 / 升级

1. 运行 `VideoCaptioner-IntelArc-Setup-v11.exe`，覆盖安装即可；
2. 保留 `%LOCALAPPDATA%\VideoCaptioner\models\openvino\.cache`，避免重复编译；
3. 旧版（v10）会在下次检查更新时看到 `v1.4.3-intel.11`。

## 验证

- PR #4 / #5 CI：Ubuntu、Windows、lint/tests/build 全部通过；
- 合并后分支 Intel CI 通过；
- 本机 v11 安装验证：`VERSION 1.4.4`、`BUILD 11`、合成路径包含
  `ffmpeg_runner`/撇号 staging；NPU 未知世代保持 60s 保守值。
