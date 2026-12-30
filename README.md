# MiniCCL

[![Linux build](https://github.com/niha717/miniccl/actions/workflows/check.yml/badge.svg)](https://github.com/niha717/miniccl/actions/workflows/check.yml)

**A small C++17 / CUDA Ring AllReduce library for Transformer gradient experiments.**
One schedule drives CPU checks, a single-GPU simulator, and a Linux NCCL point-to-point backend. This repository includes raw CUDA event samples and a PyTorch DDP integration test.

[复现实验](#单卡复现) · [多卡运行](docs/multi-gpu.md) · [算法与同步](docs/design.md) · [原始数据](results/) · [C 接口](include/miniccl/nccl.h)

## 在一张卡上能验证什么？

在一张 RTX 4060 Laptop GPU 上，将 4 个逻辑 rank 的梯度分别保存在显存的 4 行。逐个调度接收方需要 24 次 kernel 启动。把接收方映射到二维网格的 Y 轴后，每一轮只需启动一次，合计 **6 次**。用 PyTorch Profiler 单独核对了[实际 kernel 数量](results/profile.json)。

对一个四层 Transformer 的完整梯度向量，每个逻辑 rank 都有 1,186,816 个 FP32 元素。合并调度让单卡 CUDA Graph 回放的 P50 从 **115.712 μs 降到 99.328 μs**，降幅为 **14.2%**。

![单卡模拟中五种输入规模的两种调度耗时](results/latency.svg)

**测量范围**　Windows，PyTorch 2.11.0+cu128。数据始终在同一张卡上。这里测量的是本地 kernel 调度与显存访问，无法由此推断跨卡通信带宽、NCCL 加速比或训练吞吐。Linux 多卡路径已通过编译与链接，尚未在多张物理 GPU 上运行。

| 验证层次 | 做法 | 结果 |
| --- | --- | --- |
| [C++ 调度](tests/plan_test.cpp) | 1–16 个 rank，检查每轮收发、分片和最终结果 | 1,088 组通过，另测非法参数与整数边界 |
| [单卡 CUDA](results/validation.json) | 6 种 rank 数 × 15 种长度 × 2 种调度，与 CPU 求和比较 | 180 组逐元素一致 |
| [模型梯度](miniccl/validate.py) | 四份不同样本分别反向传播，归约取均值，与全批次训练对照 | 五步 SGD 中梯度最大绝对误差 7.92 × 10⁻⁹，参数为 7.45 × 10⁻⁹ |
| [DDP 钩子](results/hook.json) | 单进程 DDP，构造 4 份已知比例的梯度，检查同步和独立流模式 | 两种模式各 3 步通过，最终每步均有 5 个梯度桶 |
| [Linux 构建](.github/workflows/check.yml) | CUDA、NCCL、MPI 编译与链接，执行 CPU 测试 | [查看持续集成记录](https://github.com/niha717/miniccl/actions) |

### 读懂结果

每次实验预热 20 次，再交替测量两种调度各 100 次。CUDA Event 包围图回放，排除输入重置、图捕获和模型计算。下表对三次独立运行的各项分位数分别取中位数，单位为 μs。

| 每个 rank 的 FP32 元素数 | 逐 rank P50 | 按轮 P50 | 逐 rank P95 | 按轮 P95 | P50 降幅 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 28.672 | 9.216 | 55.296 | 29.776 | 67.9% |
| 16,384 | 28.672 | 12.112 | 44.074 | 29.762 | 57.8% |
| 262,144 | 43.008 | 26.624 | 60.826 | 27.648 | 38.1% |
| 1,186,816 | 115.712 | 99.328 | 116.736 | 100.352 | 14.2% |
| 4,194,304 | 926.720 | 889.856 | 933.939 | 906.291 | 4.0% |

小向量的相对收益更大。一个可能的原因是，向量变大后，显存读写占用更多时间。要验证这个解释还需要采集访存计数器。小向量的尾延迟也有波动，在[第三次实验](results/replay-3.json)里，1,024 元素按轮调度的 P95 高于逐 rank 调度。

## 快速开始

只需 C++17 编译器和 CMake 3.20+ 即可运行 CPU 测试。所有命令从仓库根目录执行，Windows 可使用 x64 Native Tools 命令行。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
python -m unittest discover -s tests -v
python tools/summarize.py --check
```

最后一条命令仅用 Python 标准库重新计算已提交的 3,000 个计时样本，并校验图表。它不会运行新的 GPU 实验。

## 单卡复现

需要 64 位 Python、支持 CUDA 的 PyTorch、CUDA 12 的 NVRTC 和 NVIDIA 驱动。复现环境为 Python 3.12，PyTorch 2.11.0+cu128，cuda-bindings 12.9.11。先完成上面的 CPU 构建。单卡路径通过 NVRTC 直接编译 [local.cu](src/local.cu)，无须安装 NCCL。

```sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m miniccl.validate --output runs/validation.json
python -m miniccl.check_hook --output runs/hook.json
python -m miniccl.profile --output runs/profile.json
python -m miniccl.replay --output runs/replay.json
python -m miniccl.replay --output runs/replay-2.json
python -m miniccl.replay --output runs/replay-3.json
python tools/summarize.py --root runs
```

- `validate` 使用固定随机种子的合成 token，检查整体训练步骤。模型使用 FP32、无 dropout、词表大小 512、隐藏层宽度 128 和 4 个注意力头。
- `check_hook` 使用 Gloo 在本地创建单进程 DDP，生成 `g, 2g, 3g, 4g`，验证钩子给出的梯度是否与 `2.5g` 一致。此项与上面的真实分批梯度校验使用不同的输入和容差。
- `profile` 需要 CUPTI，它在独立运行中统计 kernel 数目。其余命令可独立运行。
- `replay` 只捕获环形算子，支持 `--ranks 3 --sizes 1 257 65537` 等自定义配置。请把不同硬件和不同参数的样本分目录保存。
- 找不到动态库时可设置 `MINICCL_PLAN_LIB` 指向构建出的 DLL 或 SO。Linux 如果找不到 NVRTC，请将 CUDA 的 `lib64` 加入动态库搜索路径。

## Linux 多卡路径

使用 `ncclSend/Recv` 传输分块，自己实现 Reduce-Scatter 与 All-Gather 的调度、累加内核、临时缓冲区复用和流间依赖。支持原生 `ncclAllReduce` 基线、自研串行版和双缓冲版。每张 GPU 一个进程，支持单机连续 FP32 张量的原地求和。

[运行手册](docs/multi-gpu.md) 包含 MPI 独立对照、PyTorch DDP 接入、梯度分桶实验与 Nsight Systems 采集命令。多卡实测数据应单独记录，并保留 GPU 型号、拓扑、软件版本、原始时间线和误差检查结果。
