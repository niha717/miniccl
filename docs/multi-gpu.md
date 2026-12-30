# Linux 单机多卡实验

[返回首页](../README.md) · [算法与同步](design.md)

**当前状态**　Linux CI 编译并链接 CUDA、NCCL 与 MPI。以下命令需要至少两张物理 GPU。项目附带的单卡记录不计入本节数据。

## 1. 构建与环境记录

使用 64 位 Linux、支持 Gloo 与 NCCL 的 CUDA PyTorch、CMake 3.20+、CUDA Toolkit（含 nvcc）、NCCL 2.x 开发包，以及可选的 Open MPI。让所有进程看到同一组卡。C++ 与 PyTorch 使用匹配的 NCCL 版本。自定义安装可通过 `NCCL_HOME` 指定包含 include 和 lib 的根目录。按机器修改目标架构，示例为 8.9。

```bash
export CUDA_VISIBLE_DEVICES=0,1
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DMINICCL_NCCL=ON -DMINICCL_MPI=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
mkdir -p runs
nvidia-smi topo -m | tee runs/topology.txt
nvidia-smi --query-gpu=name,driver_version --format=csv | tee runs/devices.csv
nvcc --version
ldd build/libminiccl_nccl.so
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.nccl.version())'
```

没有 MPI 时可以将 `MINICCL_MPI` 设为 OFF 并跳过 MPI 可执行文件。Python 入口单独使用 Gloo 分发 NCCL 唯一标识。动态库路径默认为 `build/libminiccl_nccl.so`，可由 `MINICCL_NCCL_LIB` 覆盖。所有命令从仓库根目录运行。

## 2. 正确性与微基准

```bash
mpirun -np 2 ./build/mpi_smoke
torchrun --standalone --nproc-per-node=2 -m miniccl.bench \
  --tile 65536 --sizes 1024 16384 262144 1186816 4194305 \
  --warmup 20 --iters 100 --output runs/bench.json
```

MPI 程序以主机内存上的 `MPI_Allreduce` 为参考，验证 7 种长度和三种模式，检查边界哨兵及非默认流的输入输出依赖。Python 微基准在计时前核对包括空向量、短向量、尾块在内的求和结果。每轮取各 rank 中最慢的 CUDA Event 耗时，再统计 P50 和 P95。算法带宽为每个 rank 的逻辑输入字节数除以耗时，按十进制 GB/s 计算。它不表示物理链路字节数。

三种模式依次为 `native`（原生 NCCL）、`serial`（串行收发与求和）、`pipeline`（双缓冲）。`--tile` 和 `--sizes` 均按 FP32 元素计。如果单个分片小于一个 tile，流水线没有相邻切片可供重叠。建议至少检查一个超过 `4 × ranks × tile` 的向量，并分别试验 16K、64K、256K 元素的 tile。

## 3. 把通信接到训练里

```bash
torchrun --standalone --nproc-per-node=2 -m miniccl.train \
  --warmup 5 --iters 20 --bucket-mb 1 --output runs/sync.json
for bucket in 0.25 1 4 25; do
  torchrun --standalone --nproc-per-node=2 -m miniccl.train \
    --batch 8 --seq 128 --warmup 5 --iters 20 --tile 65536 --async-hook \
    --bucket-mb "$bucket" --output "runs/async-${bucket}.json"
done
```

每个进程使用固定的合成 token 批次，跨模式复用相同输入和初始化。在第二次 SGD 更新后对照默认 DDP 的梯度及参数。任意一个 rank 超出容差即停止该实验。通过后计时，记录实际梯度桶、全局 tokens/s 和逐步耗时。输入已在设备上，不包含数据加载。每步末尾同步 GPU，所以该结果对应逐步同步的工作负载。

**比较顺序**　先在相同 hook 模式下将 serial 和 pipeline 与 native 对比，尽量隔离通信实现的差异。然后比较同一实现的同步钩子与 `--async-hook`。最后以 stock DDP 作端到端参考。固定全局批量、桶大小和输入时再比较不同 tile，避免同时修改两个变量。

## 4. 性能分析

```bash
bash tools/profile.sh --async-hook --bucket-mb 1 --tile 65536
```

需要安装 [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/)。脚本按进程生成独立报告，NVTX 的 `train/<mode>` 标注计时段。打开时间线检查最后一次反向传播核与参数更新之间的等待、NCCL 内核与 `add_tile` 是否并发，以及小桶是否增加了空闲间隙。详细追踪会引入额外开销，最终速度以不带 profiler 的独立基准为准。

提交实测结论时同时附上硬件拓扑、实验参数、正确性结果和原始 JSON。若带宽提高但训练没有加速，检查通信是否已被计算覆盖，或桶重建后是否只产生一个大桶。
