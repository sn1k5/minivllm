# 主引擎 Data：请求状态、批次协议与 KV 元数据

## 1. Data 层的边界

Data 层保存跨阶段传递的事实：请求有哪些 token、当前处于什么状态、本步要算哪些位置、KV 块属于谁、哪些块可前缀复用。它不执行模型，也不直接操纵 CUDA stream。

## 2. Sequence：请求的真相来源

源码：`src/data/sequence.py`；关键类型：`Sequence`、`SequenceStatus`。

### 2.1 核心字段语义

- `seq_id`：跨 Scheduler、KV、Worker recurrent state 和 trace 的关联键。
- `token_ids`：prompt 与已提交 completion 的完整序列。
- `num_prompt_tokens`：区分输入与生成部分。
- `status`：等待、运行、抢占、完成等状态机节点。
- sampling 字段：由 `ScheduledBatch` 复制到本步执行协议。
- priority/deadline：仅在启用 SLO 调度时影响准入和排序。

### 2.2 `slots_for_range`

把逻辑 token 区间映射到物理 slot。slot 通常由 `block_id * block_size + block_offset` 得到。该函数必须覆盖分块 prefill 的部分块，不能假设调用区间总从块边界开始。

### 2.3 状态不变量

- 已提交 token 数不能因抢占而回退；回退的是未接受的 draft 或未提交计算。
- 完成后不再被 schedule。
- seq_id 复用前必须清理 hybrid state，否则新请求继承旧 GDN/PLE 历史。
- prefix 命中只代表 dense attention KV 可复用，不代表所有模型状态均可复用。

## 3. ScheduledBatch 与 SchedulerOutput：控制到计算的协议

源码：`src/data/batch.py`。

| 类型 | 作用 | 关键消费者 |
|---|---|---|
| `SeqSchedule` | 单请求本步 token 区间、slot、采样参数、draft 信息 | Batch/ModelRunner |
| `ScheduledBatch` | 本步请求集合及 prefill/decode 组织 | Executor/Control |
| `SchedulerOutput` | 可序列化 wire 格式 | 多进程 ControlChannel |
| `EngineCoreOutput` | 本步输出与完成信息 | Engine/API |

辅助函数 `_prefill_schedule`、`_decode_schedule`、`_spec_schedule` 分开构造三类请求，避免一个函数堆叠大量条件。`_sampling_fields` 集中采样参数映射。

### 审查清单

1. prefill 的 `token_ids` 是当前 chunk，还是整个 prompt？必须与 position/cu_seqlens 一致。
2. decode 的 draft 数量和验证 token 数是否一致？
3. 序列化字段是否都有默认值和明确类型？
4. request ids 是否与 trace 上下文中的顺序一致？

## 4. KVManager：调度侧 KV 门面

源码：`src/data/kv.py`；关键类：`KVManager`。

KVManager 连接 BlockManager、PrefixIndex 和可选 KVOffloader，向 Scheduler 提供“能否分配、分配哪些块、释放什么”的高层接口。它不拥有 GPU tensor；物理存储在 `compute/kv_pool.py`。

这种拆分让 `test_scheduler_cpu.py` 在没有 CUDA 的情况下测试调度和块生命周期。

## 5. BlockManager：物理块与引用

源码：`src/data/block_manager.py`；关键类型：`Block`、`BlockManager`。

- 管理空闲块和已分配块。
- 块引用计数用于前缀共享；共享块不能直接写回或单方释放。
- 新 token 追加可能触发新块分配，块表长度随之变化。
- 换出后需要区分“逻辑内容存在”与“物理 HBM 块仍驻留”。

面试或 review 时应画出一次 copy-on-write/共享释放过程；若当前实现未采用某种机制，不要凭通用 vLLM 知识声称本项目已实现。

## 6. PrefixIndex：可替换索引

| 后端 | 文件 | 适用语义 |
|---|---|---|
| none | `prefix/noop.py` | 不查找、不复用；混合模型当前强制使用 |
| hash | `prefix/hash_index.py`、`hash_util.py` | 按完整块 token 与前缀哈希精确匹配 |
| radix | `prefix/radix_index.py`、`radix_tree.py` | 用树结构查找共享前缀和管理节点 |

`make_prefix_index` 是唯一工厂入口。`compute_block_hash` 将前缀哈希纳入下一块哈希，降低不同前缀相同块内容的碰撞风险；哈希命中仍应遵守内容校验策略，不能把概率唯一性当成绝对正确性。

## 7. KVOffloader：换出账本

源码：`src/data/offload.py`，关键类型：`KVOffloader`、`RestoreJob`。

- 记录哪些淘汰满块已保存到 host。
- 前缀再次命中时建立 RestoreJob，异步恢复到可用 HBM 块。
- `HostKVBackend` 位于 Compute，负责真实 pinned storage 和拷贝。
- swap 抢占依赖此前缀/换出闭环；没有可用 host 内容时必须退回 recompute 或拒绝该策略。

混合模型的 recurrent state 没有对应的块快照，因此 KV offload 存在并不等于支持 recurrent-state swap。

## 8. 资源所有权表

| 资源 | 创建者 | 使用者 | 最终释放责任 |
|---|---|---|---|
| Sequence | Engine | Scheduler/Engine/API | Core/Scheduler 生命周期 |
| KV Block | KVManager/BlockManager | Batch/Attention | KVManager，考虑前缀引用 |
| GPU KV tensor | KVPool | attention/kv_ops | Worker/KVPool |
| Host KV | HostKVBackend | KVOffloader | executor reset/destroy |
| Hybrid LayerState | RecurrentStateManager | GDN/QSA/PLE | 完成请求 release 或 reset |
| SchedulerOutput | Scheduler | Executor/Worker | 单步消息生命周期 |

## 9. 测试与审查入口

- `test_scheduler_cpu.py`：Sequence、KVManager、BlockManager 与调度协同。
- `test_offload.py`：换出、恢复、账本边界。
- `test_ngram.py`：draft schedule 与提交语义。
- `test_hybrid_models.py`：slot/position/续算间接验证。
- 多卡 DP：检查 wire 格式序列化、request id 不冲突、CoreOutput trace 不丢失。
