# 并行：TP、PP、DP 与 EP

## 1. 四种维度不能混为一谈

| 维度 | 切分对象 | 一个请求是否跨 rank | 主要通信 | 入口 |
|---|---|---|---|---|
| TP | 单层权重、heads、experts 的中间维 | 是，同一层协同 | NCCL all-reduce/gather | `distributed/parallel_state.py`、layers |
| PP | decoder layers | 是，依次经过 stages | NCCL send/recv hidden/residual | Worker/ModelRunner |
| DP | 独立 Engine 副本 | 否，副本各自完整执行 | ZMQ/IPC 请求与输出 | `control/mp_client.py` |
| EP | MoE experts | 是，token 路由到专家所在 rank | expert dispatch/combine | `src/moe/` |

一个 TP×PP Engine 的 world size 是 `tp_size*pp_size`；EP 复用既有 rank，不额外创建 world；DP 每个副本拥有自己的 TP×PP world。

## 2. 进程组与 rank

源码：`src/distributed/parallel_state.py`。

全局 rank 按 `global_rank=pp_rank*tp_size+tp_rank` 排列。TP group 是同一 PP stage 内连续 rank；PP group 是同一 TP 列跨 stage 的 rank。另保留 world 的 CPU/Gloo group 用于控制消息与 trace 对象汇聚。

`layer_range` 是并行组的显式状态，默认为 None。未自定义时由 `get_pp_indices` 等分；自定义 `pp_layer_counts` 时通过 `set_pp_layer_ranges` 写入。模型、KVPool 和 PLE 必须读取同一边界。

## 3. TP：权重与数学

### 3.1 Linear

- `ColumnParallelLinear`：切输出维，Q/K/V、gate/up 常用。
- `RowParallelLinear`：切输入维，输出需要 all-reduce。
- `QKVParallelLinear`：处理 GQA 的 Q heads 与 KV heads。
- `MergedColumnParallelLinear`：处理 gate/up 等融合权重。
- `VocabParallelEmbedding/ParallelLMHead`：词表维分片。

`_tp_meta` 同时支持显式 tp 参数和默认进程组，并验证两者一致。weight loader 与参数绑定，避免加载器不知道切分维度。

### 3.2 Hybrid 投影

`hybrid/projections.py` 针对 Gated QKV、Qwen4 QKV、Qwen3-Next QKVZ 和 BA 自定义按 head 分片。GDN 的 K-head/V-head 重复关系使“直接均分整个输出维”不等价。

indexer、partial RoPE、zero-centered norm 也须保持每个 TP 分片与完整模型一致。当前 tiny parity 主要是 tp=1；真实 TP 数值仍需 GPU/分布式测试。

## 4. PP：层区间与中间张量

每个 rank 只创建本 stage 层。checkpoint 名称中的全局 N 必须先经 `layer_range` 转为本地索引。KVPool 只为本 stage 的 full/indexed 层分配缓存，并使用连续本地 KV id。

首 stage 做 embedding；中间 stage 接收 hidden/residual；末 stage 做 final norm、LM head 和 sample。`_sampler_rank=(pp_size-1)*tp_size`，即末 stage 的 tp0。

不均分 PP 可适配异构显存，但层数相同不代表显存相同：MoE 层、KV 层、PLE 和 shared expert 都可能造成偏差。真实划分应根据分层显存测量，而非只按层数。

## 5. Executor 控制通道

`MultiprocExecutor` 启动/管理 Worker，rank0 广播 `ControlCommand`。`worker_loop` 在非 driver rank 循环接收：

- execute：执行同一 SchedulerOutput。
- reset_kv：重建缓存和清 hybrid 状态。
- release_states：释放完成请求。
- shutdown：退出并清理。

调度只发生在 driver；其他 rank 不独立运行 Scheduler，否则队列或 KV 决策会分叉。采样结果由 sampler rank 经 Gloo 返回。

## 6. EP：专家映射与后端

`MoEParallelConfig.from_engine` 在 EP 开启时把 expert 维切到现有 ranks，attention 仍按 TP 语义。`local_expert_range` 定义本 rank 专家区间，`make_expert_map` 输出本地 id 或 `-1`。

Experts 只执行本地路由，远端/本地结果需要按协议合并。全远端时保留 `-1` 并返回零本地贡献。offload 在本地专家集合上再进行 packed id 映射。

`resolve_moe_backend` 根据硬件与扩展选择 Torch/CUTLASS/Triton。EP 通信正确性与 fused kernel 正确性应分别对照，再组合测试。

## 7. DP：副本而非切层

`MPClient` 为每个副本派生配置：dp=1、独立设备和 rendezvous。请求按副本路由，各副本独立 Scheduler/KV/model。`CoreOutput` 携带 traces 到 API 进程，保留 dp_rank。

DP 提升多请求吞吐，但不降低单模型单副本权重占用，也不让单请求跨副本加速。缓存感知路由可以提高 prefix 命中，但会引入负载不均。

## 8. Trace 汇聚

同一 Engine 的 Worker 每步通过 Gloo `all_gather_object` 汇聚事件到 rank0；DP 再通过 CoreOutput 回传。事件必须带 rank/tp/pp/dp 标签，否则无法区分同名 stage。

all_gather_object 是同步集合调用：任一 rank 未进入都可能阻塞。异常路径、空 batch、关闭和 release 命令的调用一致性必须在多进程验收中重点检查。

## 9. 测试现状

- `tests/distributed/test_moe_parallel.py`：MoE 并行入口。
- GPU MoE/dense 测试提供执行框架，但 CPU 环境跳过。
- hybrid parity 已证明 tp=1 的 tiny 官方数值，不证明 TP/PP。
- 当前无真实 RTX 4090 多卡运行结论。

建议最小矩阵：TP2 dense、TP2 MoE、PP2 dense、PP2 hybrid、TP2×PP2、EP2、DP2，以及各组合的完成/异常/reset。每个用例保存输出对照、trace、显存和吞吐。

## 10. 方案取舍

- **为什么 DP 不进入 NCCL world？** 副本不需要每步同步梯度或张量，独立调度减少耦合。
- **为什么 Gloo+NCCL 两套？** 控制对象和采样列表适合 CPU/Gloo，模型张量集合通信适合 GPU/NCCL。
- **为什么 layer_range 显式保存？** 隐式等分假设在不均分 PP 下会让模型和 KV 层边界分叉。
- **为什么多卡观测不能只留 rank0？** rank0 的 executor 时间包含等待，但真正慢点可能在其他 rank 的某一层/阶段。
