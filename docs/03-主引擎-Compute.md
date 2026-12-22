# 主引擎 Compute：Worker、ModelRunner 与设备执行

## 1. 职责分层

Compute 将调度线格式变成真实张量计算，但不决定请求优先级。

```text
Worker（设备/模型/KV/分布式生命周期）
  → ModelRunner（一个 batch 的 prefill/decode/PP 编排）
    → Batch（CPU 元数据到 GPU buffer）
    → models/layers/moe（数学与算子）
    → KVPool（物理 KV 存储）
    → Sampler（logits 到 token）
```

## 2. Worker：资源所有者

源码：`src/compute/worker.py`，关键类：`Worker`。

### 2.1 初始化顺序

1. `__init__` 解析 rank、设备、dtype，配置 trace rank 标签。
2. `init_environment` 设置 CUDA/FlashInfer 环境，建立 world、TP、PP 和 EP 状态。
3. `_load_model` 通过 `models/factory.create_model` 创建模型；不要在 Worker 内继续增加模型 if/else。
4. `move_model_to_device` 放置模型；专家卸载开启时 Experts 的 CPU 源权重不能被整体 `.cuda()` 移走。
5. `initialize` 建立 KVPool、ModelRunner 和 Sampler，并测量可用显存。

PP layer range 先确定，再创建模型和 KVPool；二者必须使用同一份范围，否则会出现“模型少层、KV 多层”或全局层号错位。

### 2.2 执行与 trace

`execute_model` 接收 `SchedulerOutput`，建立统一 step/request 上下文，记录执行、prefill、decode、sampling 和 D2H 阶段。`sync_traces` 在 world>1 时使用 Gloo `all_gather_object` 汇聚到 rank0；world=1 直接返回。

Gloo 传事件、NCCL 传模型集合通信张量，二者目的不同。trace gather 是同步开销，必须在 GPU 验收中测量，不应宣称“零成本”。

### 2.3 清理

- `release_states(seq_ids)` 只清请求私有 recurrent 状态。
- `reset_kv` 同时清 KV 与 hybrid 状态，避免新请求复用旧卷积/GDN 状态。
- `destroy_environment` 按 runner → KV → model → parallel group 的顺序释放。

## 3. ModelRunner：批次执行器

源码：`src/compute/model_runner.py`，关键类：`ModelRunner`。

### 3.1 输入准备

- 将 `SeqSchedule` 转成 token、position、slot mapping、cu_seqlens、block table。
- prefill 可使用变长 attention；decode 通常一个请求一个 query token，投机验证时一请求多个 draft token。
- pinned CPU buffer + H2D 降低分配开销；采样结果使用 CPU buffer 承接 D2H。
- hybrid 模型在 forward 前绑定请求状态；PP 中间 hidden 必须保留 shape 和 residual 约定。

### 3.2 Prefill 与 Decode

| 路径 | query 含义 | KV 写入 | 特殊状态 |
|---|---|---|---|
| 首次 prefill | prompt 的一段 token | 写入新 slots | 新建 GDN 卷积/递归、QSA、PLE 历史 |
| 分块 prefill | prompt 后续 chunk | 追加 slots | 必须续用同一 seq state，position 不得归零 |
| decode | 每个请求的新 token | 追加一个 slot | recurrent state 前进一步 |
| n-gram verify | 原 token + 多个 draft | 为验证位置预留/写入 | 当前 hybrid 禁用，dense 按接受长度提交 |

### 3.3 PP 边界

只有第一个 PP stage 读取 token embedding，中间 stage 接收 hidden/residual，最后 stage 产生 logits 并采样。混合模型的 recurrent state 属于拥有对应层的 rank；PLE 所需原始 token 也必须在相关 stage 可得。该路径已编码，但仍需真实多卡 checkpoint 验证。

### 3.4 CUDA Graph

`cuda_graph.py` 的 `CUDAGraphRunner` 复用固定 buffer 捕获 decode。动态 batch 通过 padding 对齐捕获容量，输出只取有效区域。PP 的 send/recv 不放进图内。混合模型目前强制 eager，因为 recurrent state 与图重放组合尚未证明安全。

## 4. Batch：设备元数据

源码：`src/compute/batch.py`，关键类：`Batch`。

- `_pinned` 管理可复用 pinned host buffer。
- `_h2d` 只复制有效长度，避免把上一批残留当成当前数据。
- `_gpu` 统一构造设备张量。

审查时重点检查 dtype：token/slot/cu_seqlens/block table 多为整型，hidden/logits 使用模型 dtype；不能用一个“统一 float tensor”隐式转换索引。

## 5. KVPool：物理缓存

源码：`src/compute/kv_pool.py`。

`get_kv_dims` 从 HF config 得到 KV heads/head dim；KVPool 通过 `registry.layer_types` 只给 full/indexed attention 分配缓存。PP 只遍历本 stage 层，并为每层分配连续本地 KV layer id。

CPU 测试使用小块池和 `kv_reference.py`；GPU 使用 `kv_ops.py` 的 Triton/FP8 路径。两者接口一致，但 CPU 对照不验证 kernel 性能。

## 6. Sampler 与输出

源码：`src/compute/sampler.py`。

- greedy 直接 argmax。
- 随机采样组合 temperature/top-k/top-p 与 Gumbel 随机性。
- 采样只发生在 `_sampler_rank` 对应进程。
- D2H 后将 token ids 交给 Control；Control 再更新 Sequence，ModelRunner 不自行决定 EOS 完成语义。

## 7. 设备放置与专家卸载

`device.py` 的 `move_model_to_device` 需要区分：

- 普通参数：迁移到目标 GPU。
- offloaded Experts：源权重保留 CPU，GPU 缓存按需创建。
- 非持久 buffer：按模块语义迁移，不能把 request history 当 checkpoint 参数。

## 8. 可维护性检查

新增模型时优先改 `registry.py`、`factory.py` 和独立模型文件，而不是向 ModelRunner 加模型名分支。新增请求私有状态时，应回答：在哪创建、如何续算、如何随抢占回滚、完成时谁释放、PP 哪个 rank 持有。如果无法回答，必须显式禁用不安全组合。

## 9. 测试定位

- `test_hybrid_models.py`：tiny 模型完整/分块 prefill、KVPool/状态自洽。
- `test_hybrid_parity.py`：官方实现逐值对照。
- `test_expert_offload.py`：设备与专家存储相关边界。
- `tests/gpu/test_dense_smoke.py`、`test_moe_cudagraph.py`：真实 CUDA 路径，需要 GPU 验收。
