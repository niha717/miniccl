# 环形调度与同步

[返回首页](../README.md) · [多卡实验](multi-gpu.md)

## 一个例子

有三个参与者，每人持有八个元素。先将每个向量划为 A、B、C 三块，长度依次为 3、3、2。每轮将指定块交给右邻居，同时从左邻居接收另一块。表格中的箭头表示本 rank 发出和收到的块。

| 轮次 | rank 0 | rank 1 | rank 2 | 接收操作 |
| --- | --- | --- | --- | --- |
| 0 | A → C | B → A | C → B | 累加 |
| 1 | C → B | A → C | B → A | 累加 |
| 2 | B → A | C → B | A → C | 覆盖 |
| 3 | A → C | B → A | C → B | 覆盖 |

第二轮结束后，rank 0 拥有完整的 B，rank 1 拥有 C，rank 2 拥有 A。后两轮只转发已完成的分块，最终每个参与者都得到完整的和。

[Plan](../include/miniccl/plan.hpp) 以商和余数确定边界，前 `n % p` 个分块各多一个元素。任意相邻参与者的发送和接收区间严格匹配。允许空块，不填充。每个进程只计算自己当前所需的步骤，调度对象使用常量空间。单卡测试为了方便检查，会把整个调度表导出给 Python。

## 为什么合并同轮 kernel 是安全的？

在一轮中，每一行只写自己的接收区间。下一行从该行读取另一个区间，这两个区间互不重叠。各行可以并发执行。跨轮数据有依赖，因此保留同一 CUDA 流上的 kernel 边界。p 个参与者的基线需要 2p(p−1) 次启动，二维网格需要 2(p−1) 次。对 p=1 或空输入直接返回。

CPU 测试从每轮不可变快照读取数据，避免依赖原地执行顺序。GPU 测试另行使用独立求和参考。模型实验采用两套参数，一套按分片归约训练，一套按全局批量训练，每一步比较梯度和更新后的参数。浮点加法顺序可能改变末位，数值判定采用绝对误差和相对误差联合阈值。

## 真实通信的依赖关系

[NCCL 传输](../src/nccl.cu) 中每个 rank 只持有本地向量，收发通过 NCCL 点对点接口分组提交。每块再分成多个 tile，每个 tile 的大小单位为 FP32 元素。空切片只在匹配的收发两端跳过。

1. 调用方流记录输入就绪事件，通信流等待该事件，避免读到未完成的梯度。
2. 串行版在通信流中依次执行收发和累加。双缓冲版用两个接收槽，通信流收到一片后记录事件，计算流等待事件再执行累加。
3. 第 i 片复用第 i−2 片的槽，必须先等对应的消费事件。每轮结束时通信流等待本轮所有累加完成，因为下一轮会转发刚得到的结果。
4. All-Gather 直接接收到最终位置。通信流记录完成事件，调用方流等待该事件。C 接口返回只代表提交完成。
5. DDP 通信钩子按参与者数对等批量梯度取均值。同步模式先等待调用方流完成。独立流模式先等待梯度生产流，将结果发布到具备 CUDA 设备信息的 Future，由消费者等待完成事件。

每个上下文持有 `2 × tile_elems × sizeof(float)` 字节的临时数据区。共享上下文不支持多个主机线程并发提交。程序假设所有进程按相同顺序调用相同模式、长度和分块参数。如果某个进程失败，需要终止整个作业。

## 实现参考

- [NCCL 集合通信语义](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) 与 [分组点对点收发](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html)
- [PyTorch DDP register_comm_hook](https://docs.pytorch.org/docs/2.11/generated/torch.nn.parallel.DistributedDataParallel.html#torch.nn.parallel.DistributedDataParallel.register_comm_hook) 与 [Future 的流同步约定](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/futures/__init__.py)
- [NVIDIA nccl-tests](https://github.com/NVIDIA/nccl-tests) 可用于独立核查平台性能。
