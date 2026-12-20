# DirectML 训练算子调优与复测

## 官方资料和用法

| 资料 | 这次采用的方法 |
| --- | --- |
| [NVIDIA 的 AI 编程助手技能目录](https://github.com/NVIDIA/skills)及 [cuTile 自动调优指南](https://github.com/NVIDIA/skills/blob/main/skills/tilegym-cutile-autotuning/SKILL.md) | 固定输入规格，交替测试原路径和候选路径，独立核验结果。 |
| [NVIDIA TensorRT-LLM 的 Nsight Compute 分析指引](https://github.com/NVIDIA/TensorRT-LLM/blob/main/.claude/skills/perf-nsight-compute-analysis/SKILL.md)及 [Memory-Limited Layers User’s Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-memory-limited/index.html) | 先看整步，再看具体算子。对归一化关注中间张量的读写次数。 |
| [AMD 的 AI 编程助手技能目录](https://github.com/amd/skills)及 [Magpie 算子评测指南](https://github.com/amd/skills/blob/main/skills/magpie-kernel-evaluator/SKILL.md) | 分开测量数值正确性、单算子时延和完整训练步。 |
| [AMD HIP 性能优化原理](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/performance_optimization.html)及 [性能调优指南](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/performance_guidelines.html) | 区分算力、内存和调度开销。将多次小参数更新合并为一次批量计算。 |
| [微软 DirectML 均值方差归一化说明](https://learn.microsoft.com/en-us/windows/win32/api/directml/ns-directml-dml_mean_variance_normalization1_operator_desc) | 对照归一化轴、方差、缩放、偏移及 epsilon 的语义。实际入口使用 PyTorch 暴露的原生算子。 |

这次在 Windows 上通过 torch-directml 调用 GPU。以上 CUDA、HIP 和编程助手资料用于指导实验设计。基准直接测量 DirectML 执行耗时，不依赖 CUDA、ROCm 或代理插件。

## 训练接口

```python
from Direct_AMD_train import enable, resolve_device
from Direct_AMD_train.optim import PackedAdamW

enable(framework="torch")
model = model.to(resolve_device("dml"))
optimizer = PackedAdamW(model.parameters(), lr=1e-4, foreach=False)
```

**LayerNorm** 随 torch 补丁启用。连续 FP32 输入的单轴归一化在 2 至 4 维、末维至少 32 且需要梯度时，使用 `torch.native_layer_norm` 返回的归一化值与标准差倒数。仿射运算独立执行，避免从可能为零的权重反推归一化值。反向显式计算所需梯度，二阶求导会重新构建输入依赖。其他符合既有补丁条件的形状沿用分解实现。推理和 CPU 调用遵循原路径。浮点归约顺序会影响末位，极低方差输入需按应用容差另测。

**PackedAdamW** 需要显式选用，标准 `torch.optim.AdamW` 的接口保持不变。适用于单参数组、同一 DirectML 设备、步数相同的连续稠密 FP32 参数。每步重新读取权重和梯度，合并一阶、二阶状态，调用 PyTorch AdamW 后写回独立状态。没有梯度的参数跳过权重衰减和计步。支持按原格式保存、从标准 AdamW 状态恢复、调整学习率和在步骤间修改权重。CPU、多参数组、不同步数、少于 8 个活跃参数、AMSGrad、foreach 或 fused 等配置调用原优化器。

打包需要临时存放扁平权重、梯度和两组动量。额外缓冲约为活跃参数 FP32 大小的四倍，另有计算临时量。单个大矩阵或显存紧张的任务应先测内存峰值。已有专用连续缓冲实现的项目应分别测速后选择。

## 复测

在已安装本仓库及测试依赖、可以访问 DirectML 设备的环境中，从仓库根目录执行以下命令。

```powershell
python -m pytest tests -q --tb=short
python -m examples.benchmark_training_ops --rounds 10 --inner 6
```

2026-12-20，Windows，AMD Radeon Pro VII 16 GB，torch 2.4.1，torch-directml 0.2.5.dev240914。训练与视频提取在独占测试期间暂停。预热后交替顺序计时 10 轮，每轮末从设备读回依赖计算结果的张量，取每次操作的中位数。LayerNorm 每轮每种实现运行 6 次，包含前向与反向。AdamW 每轮每种实现执行一次优化器更新。测量包括框架调度和同步开销。

| 工作负载 | 原实现 ms | 新实现 ms | 原耗时 / 新耗时 |
| --- | ---: | ---: | ---: |
| LayerNorm 32 × 75 × 256，含输入梯度 | 1.334 | 1.040 | 1.28× |
| LayerNorm 128 × 75 × 256，含输入梯度 | 3.295 | 2.641 | 1.25× |
| LayerNorm 32 × 75 × 2818，冻结输入 | 1.312 | 0.908 | 1.44× |
| LayerNorm 32 × 75 × 5378，冻结输入 | 2.274 | 1.498 | 1.52× |
| LayerNorm 128 × 75 × 5378，冻结输入 | 8.436 | 5.327 | 1.58× |
| AdamW，256 个参数张量 | 151.741 | 89.274 | 1.70× |

LayerNorm 基准的原实现为此前的逐操作均值和方差归一化。AdamW 基准的对照为启用相同 torch 补丁的标准单张量实现。基准会检查前向、梯度、参数和动量，实际结果随设备、输入尺寸及并发任务变化。单算子数值不能直接折算为整项训练加速比。
