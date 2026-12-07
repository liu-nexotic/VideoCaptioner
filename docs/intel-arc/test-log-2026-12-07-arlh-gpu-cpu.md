# 2026-12-07 ARL-H 285H：GPU / CPU 回归测试

测试目的：在零售版 Core Ultra 9 285H 上检查 **155H QS 的 iGPU/CPU 问题是否复现**，
并与 NPU 240 秒分块结果对比。

| 项目 | 值 |
| --- | --- |
| 机器 | LENOVO 21TU，Core Ultra 9 285H 正式版 |
| 内存 | 31.4 GB |
| iGPU | Arc 140T 16GB，驱动 `32.0.101.9175`，`DEV_7D51` |
| NPU | Intel AI Boost，驱动 `32.0.100.5600`，`DEV_7D1D` |
| OS | Windows 11 专业版 `10.0.26300` |
| OpenVINO | `2026.4.1-22982` |
| 应用 | v11，`1.4.4.dev7+g4c512e4bd`，`INTEL_BUILD=11` |
| 测试音频 | `test.mp4` 22:20.13 → 16 kHz 单声道 WAV，`1340.1 s` |
| 模型 | `whisper-large-v3-turbo-int8-ov` |

---

## 1. GPU 最小复现（QS 的 fp16/int8 编译问题）

直接对 `openvino_encoder_model.xml` 做 `[1,128,3000]` 编译 + 推理，每次独立进程：

| 配置 | 结果 | 耗时 |
| --- | --- | --- |
| `INFERENCE_PRECISION_HINT=f32` | `COMPILED` / `INFERRED` / `OK` | 6.09 s |
| 默认（不传 hint） | `COMPILED` / `INFERRED` / `OK` | 4.07 s |
| `INFERENCE_PRECISION_HINT=f16` | `COMPILED` / `INFERRED` / `OK` | 3.07 s |
| `INFERENCE_PRECISION_HINT=fp16` | 失败：`Invalid value: fp16` | 1.01 s |

结论：

- **没有复现** 155H QS 的 iGPU fp16 `0xc0000409` / `ucrtbase.dll` abort；
- **没有复现** QS 的 `CL_OUT_OF_HOST_MEMORY` / `clBuildProgram -6`；
- 默认精度和 f16 都能在 Arc 140T 上编译、推理；
- `fp16` 是 **应用层的参数映射 bug**：OpenVINO 只接受 `f16`，v11 的
  `VIDEOCAPTIONER_OPENVINO_GPU_PRECISION=fp16` 会把非法值传给
  `INFERENCE_PRECISION_HINT`。本分支已修为映射到 `f16`。

## 2. GPU 转写（f32，应用默认核显策略）

```text
设备：GPU · Intel(R) Arc(TM) 140T GPU (16GB) (iGPU) (int8, f32)
分块：240 s × 6
```

| 块 | 音频 | 耗时 | 倍速 |
| --- | --- | --- | --- |
| 1/6 | 240.0 s | 42.9 s | 5.6x |
| 2/6 | 240.0 s | 43.2 s | 5.6x |
| 3/6 | 240.0 s | 43.4 s | 5.5x |
| 4/6 | 240.0 s | 34.3 s | 7.0x |
| 5/6 | 240.0 s | 41.5 s | 5.8x |
| 6/6 | 140.1 s | 11.7 s | 11.9x |
| **合计** | **1340.1 s** | **217.1 s** | **6.2x** |

- 无崩溃、无回退；
- SRT 35,989 字节；
- 比旧 155H QS 的 iGPU f32（约 7.0x）略慢/接近，没有明显提升；
- 明显慢于同机 NPU 240 秒分块（12.4x）。

## 3. CPU 转写（int8）

```text
设备：CPU · Intel(R) Core(TM) Ultra 9 285H (int8)
分块：240 s × 6
```

| 块 | 音频 | 耗时 | 倍速 |
| --- | --- | --- | --- |
| 1/6 | 240.0 s | 35.6 s | 6.7x |
| 2/6 | 240.0 s | 35.8 s | 6.7x |
| 3/6 | 240.0 s | 40.5 s | 5.9x |
| 4/6 | 240.0 s | 38.3 s | 6.3x |
| 5/6 | 240.0 s | 40.8 s | 5.9x |
| 6/6 | 140.1 s | 20.1 s | 7.0x |
| **合计** | **1340.1 s** | **211.1 s** | **6.3x** |

- 无崩溃、无 WER `Kernel_141` / `Kernel_124`；
- SRT 35,395 字节；
- 与 GPU f32 基本持平，略慢于 155H QS 的 CPU 7.0x 记录（音频/负载不同，
  不能直接对比）。

## 4. 与 NPU 240 秒分块的对比

| 设备 | 分块 | 总耗时 | 倍速 | 结果 |
| --- | --- | --- | --- | --- |
| **NPU** | 240 s × 6 | **108.4 s** | **12.4x** | 完成，无错误 |
| GPU (Arc 140T, f32) | 240 s × 6 | 217.1 s | 6.2x | 完成 |
| CPU | 240 s × 6 | 211.1 s | 6.3x | 完成 |

在该 22:20 视频上，**NPU 明显最快**；GPU f32 与 CPU 接近，GPU 没有速度优势。

## 5. QS 问题回归结论

| QS 问题 | 285H 正式版结果 |
| --- | --- |
| iGPU fp16 计算 `0xc0000409` abort | **未复现**；默认/f16/f32 均正常 |
| iGPU int8/无 f32 `CL_OUT_OF_HOST_MEMORY` | **未复现**；默认无 hint 正常 |
| CPU `Kernel_124` / PMC | 未观察到 |
| NPU `DEVICE_LOST` | 未出现；历史长音频为 `KV-Cache is full`，见 NPU 报告 |

结论：**QS 上的 iGPU 编译/精度问题没有在这台 285H 正式版上复现**。GPU/CPU 都稳定，
但性能不如 NPU；长音频优先 NPU 240 秒（在更多真实文件验证后），GPU f32/CPU 作为
稳定兜底。

## 6. 发现的应用层 bug

v11 中：

```text
VIDEOCAPTIONER_OPENVINO_GPU_PRECISION=fp16
```

会把 `fp16` 传给 OpenVINO 的 `INFERENCE_PRECISION_HINT`，而 OpenVINO 2026.4.1
只接受 `f16` / `f32` / `dynamic`，导致：

```text
Invalid value: fp16 for property: INFERENCE_PRECISION_HINT
Supported values: { f16, f32, dynamic }
```

本分支已修：`fp16` / `f16` 统一映射到 OpenVINO 的 `f16`；iGPU 默认仍是 f32。

## 7. 证据

- [`evidence/arlh-285h-gpu-cpu/gpu_encoder_f32.out.txt`](evidence/arlh-285h-gpu-cpu/gpu_encoder_f32.out.txt)
- [`gpu_encoder_default.out.txt`](evidence/arlh-285h-gpu-cpu/gpu_encoder_default.out.txt)
- [`gpu_encoder_f16.out.txt`](evidence/arlh-285h-gpu-cpu/gpu_encoder_f16.out.txt)
- [`gpu_encoder_fp16.err.txt`](evidence/arlh-285h-gpu-cpu/gpu_encoder_fp16.err.txt)
- [`test_gpu_f32.err.txt`](evidence/arlh-285h-gpu-cpu/test_gpu_f32.err.txt)
- [`test_cpu.err.txt`](evidence/arlh-285h-gpu-cpu/test_cpu.err.txt)

测试输入：`C:\Users\Public\Documents\test_16k.wav`（由 `test.mp4` 提取）。
