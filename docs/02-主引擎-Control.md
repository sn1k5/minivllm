# 主引擎 Control：请求、调度与执行控制

## 1. 为什么单独拆 Control

Control 不拥有模型权重，也不直接写 KV 显存。它负责“哪些请求现在运行、本步得到什么 token、哪些资源可以释放”。这样调度策略可以单测，单/多进程执行器可以替换，API 不需要了解 Worker 内部。

### 文件职责

| 文件 | 单一职责 | 不应放入的内容 |
|---|---|---|
| `engine.py` | 对外门面、tokenizer、请求登记、输出转发 | 模型层实现、KV kernel |
| `client.py` | 选择同进程或 DP 客户端 | 具体调度算法 |
| `core.py` | 一个 engine step 的事务边界 | CUDA kernel、HTTP 协议 |
| `scheduler.py` | 等待/运行/抢占/完成状态转移 | 模型 forward |
| `executor.py` | 将调度线格式交给一个或多个 Worker | 请求优先级决策 |
| `mp_client.py` | DP 子进程协议、副本路由、trace 回传 | TP/PP 数学 |

## 2. Engine：稳定的外部接口

源码：`src/control/engine.py`，关键类：`Engine`。

- `add_request` 接收 token ids 与 `SamplingParams`，建立 `Sequence` 后交给 client。
- `step` 驱动一次核心步进并返回输出；调用方通过 `Sequence` 观察完成状态。
- `destroy` 必须向下释放 executor、CUDA/分布式资源，不能只清空 Python 列表。
- tokenizer 和 EOS 在门面解析，再以明确参数交给 Core，避免 Core 隐式读取全局模型配置。

审查重点：外部传入的是不可变配置还是可变运行时对象；`step` 返回后请求是否仍被等待队列和运行队列同时持有。

## 3. EngineCore：一步的编排顺序

源码：`src/control/core.py`，关键类：`EngineCore`。

### 3.1 初始化

1. 配置本进程 trace。
2. 创建或接收 executor。
3. `_init_kv()` 获取可用块数，再构造 Scheduler。
4. 若 `spec_algorithm=ngram`，向 Scheduler 注入 `NgramProposer`。

KVManager 在 Scheduler 之前创建，因为调度需要知道剩余块数；模型权重由 Worker/Executor 延迟初始化。

### 3.2 `step()` 的六个阶段

| 阶段 | 调用 | trace stage/上下文 | 结果 |
|---|---|---|---|
| 调度 | `scheduler.schedule()` | `scheduler.schedule` | `ScheduledBatch`、本步 request ids |
| 执行 | `executor.run(batch)` | `executor.run` | prefill/decode 数量 |
| 读采样 | `executor.read_samples` | `executor.read_samples` | CPU token ids |
| 状态更新 | `scheduler.update(...)` | `scheduler.update` | 新 token、完成与抢占状态 |
| trace 同步 | executor/Worker 路径 | 同一 `step_id` | 多 rank 事件汇聚 |
| 状态释放 | `executor.release_states(finished)` | 请求完成边界 | 清除 GDN/QSA/PLE 状态 |

这些阶段共享 `step_id` 和 request ids，因此能把一次调度和它引发的各 rank GPU 执行关联起来。异常 span 标记 `status=error`，异常文本位于 `attrs.error`。

### 3.3 空步与资源耗尽

`_MAX_IDLE_STEPS` 防止“还有请求、但调度永远为空”的静默死循环。空 batch 与正常运行 batch 必须区分：没有请求是正常空闲；有未完成请求却长期无法分配 KV 是需要显式诊断的异常。

## 4. Scheduler 接口契约

源码：`src/control/scheduler.py`，关键类：`Scheduler`。

- 输入：等待请求、正在运行请求、KVManager 可用块、token 预算和投机配置。
- 输出：`ScheduledBatch`，而非直接调用模型。
- `update` 消费采样 token，处理 EOS/长度上限、draft 接受与资源释放。
- 抢占时保留请求语义，但释放或换出物理资源；恢复后必须重建连续可计算状态。

详细策略与代价模型见 `05-调度与请求生命周期.md`。

## 5. Executor：控制与计算的防腐层

源码：`src/control/executor.py`。

### `UniprocExecutor`

直接调用同一个 Worker，适合 `tp=pp=1`。KV offload 只在这里附着，因为单进程拥有完整块表和显存池。

### `MultiprocExecutor`

- rank0 既是 driver 又是本地 Worker。
- `ControlCommand` 承载 execute/reset/release/shutdown。
- Gloo 控制通道传输 CPU 对象；模型 TP/PP 张量使用 NCCL。
- `_sampler_rank` 固定到最后一个 PP stage 的 tp0。
- 完成请求通过 `release_states` 控制命令释放所有 rank 的 hybrid state。

不要把调度决策复制进 worker loop；worker loop 只执行命令，否则多 rank 可能产生不一致决策。

## 6. Client 与 DP

`InprocClient` 是同进程转发；`MPClient` 是 DP 副本客户端。DP 不加入一个 Engine 的 NCCL world，每个副本独立拥有 Scheduler/KV/模型。`CoreOutput` 除 token 输出外还携带 traces，API 进程收到后调用 `ingest_trace_events`。

这条链路尚未在真实多进程 DP+TP/PP 环境验收，尤其要检查 IPC 异常、关闭时序、事件重复和背压。

## 7. 请求资源释放清单

请求完成时至少核对：

1. Scheduler 不再持有运行状态。
2. KV 块和前缀引用按所有权释放。
3. `Executor.release_states(seq_ids)` 被调用。
4. 每个 Worker 的 `RecurrentStateManager` 删除相应 `ActiveSequence`。
5. trace 仍保留该请求最后一步，便于事后诊断。

## 8. 测试与验收

- `tests/unit/test_scheduler_cpu.py`：调度、抢占和状态转移。
- `tests/unit/test_ngram.py`：调度输出与 draft/verify 协同。
- `tests/unit/test_tracing.py`：step/request 上下文及异常/汇聚基础语义。
- `tests/gpu/test_dense_smoke.py`：真实 Engine 路径，但当前 CPU 环境跳过。
- 多卡必测：所有 rank 完成同一请求、异常时进程退出、KV reset 后 recurrent state 清空。

## 9. 常见质询

**为什么不让 Engine 直接调用 Worker？** 直接调用会混合 API、调度、进程拓扑与资源生命周期。现有 Core/Executor 边界让 CPU 调度测试无需 CUDA，也让多卡广播不侵入请求状态机。

**为什么释放 hybrid state 要跨 rank？** 每个 PP/TP rank 都可能持有该请求的部分层状态，只在 rank0 删除会造成其他 rank 内存增长和 seq_id 复用污染。
