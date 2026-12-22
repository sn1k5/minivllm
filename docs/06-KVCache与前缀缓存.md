# KV Cache、前缀复用与主机换出

## 1. 四层结构

| 层 | 源码 | 负责内容 |
|---|---|---|
| 调度门面 | `src/data/kv.py::KVManager` | 可用块、分配/释放、offload 协调 |
| 块与引用 | `src/data/block_manager.py` | block table、空闲块、cached block |
| 前缀索引 | `src/data/prefix/` | none/hash/radix 查找与发布 |
| 物理存储 | `src/compute/kv_pool.py::KVPool` | GPU/CPU 上的 K/V tensor |
| 读写算子 | `src/compute/kv_ops.py`、`kv_reference.py` | slot 写入、padded gather、FP8 |

分层的核心价值：CPU 调度测试不必分配 CUDA 显存，模型也不应自行修改空闲块队列。

## 2. 地址映射

每个逻辑 token 位置 \(p\) 对应：

\[
block\_index=\left\lfloor\frac{p}{block\_size}\right\rfloor,\qquad
offset=p\bmod block\_size
\]

若该请求的物理块号为 \(b\)，则：

\[
slot=b\cdot block\_size+offset
\]

`Sequence.block_table` 保存逻辑块到物理块的映射；`slots_for_range` 生成写入位置；attention 使用 block table 读取历史 KV。分块 prefill 时，新 chunk 的 slot 从全局位置计算，而不是从 0 开始。

## 3. KVPool 的 shape 与层数

`get_kv_dims` 读取 KV head 数和 head dim。普通 Qwen3 通常每层都有 KV；Qwen3-Next/Qwen4 是混合结构：

- `full_attention`：需要 KV。
- `indexed_attention`：Qwen4 QSA 仍需 full KV，另加索引打分。
- `linear_attention`/GDN：使用 recurrent state，不分配 KV。
- PLE：保存 token/卷积历史，不分配 KV。

因此 KV 层数必须由 `registry.layer_types` 和 `full_attention_count` 推导，不能直接使用 `num_hidden_layers`。PP 下只分配本 stage 的 KV 层，并给它们连续本地 id；checkpoint 全局层号与本地 KV id 不可混用。

## 4. 写入与读取

### 写入

`store_kvcache` 接收 key/value、K/V cache、slot mapping 和可选 scale：

- auto 精度：按 cache dtype 写入。
- FP8：量化并保存 scale，读取时反量化。
- CPU：`store_kvcache_reference` 用简单索引赋值定义语义。

### 读取

- FlashAttention paged 路径直接使用物理 KV cache 与 block table。
- Torch/CPU 路径通过 gather 形成连续历史，供 `_torch_attention` 或 QSA 使用。
- padded gather 需要有效长度，padding 不能被当作真实 token 参与 attention。

## 5. Prefix Cache

### Hash

`compute_block_hash(token_ids, prefix)` 把当前完整块内容和前序哈希结合。`HashPrefixIndex` 以块为单位发布/查询，适合精确完整块复用。

### Radix

`RadixTree` 以 token 前缀组织节点，`RadixPrefixIndex` 封装请求匹配和发布。优势是共享前缀结构清晰，成本是节点维护、引用与淘汰逻辑更复杂。

### 安全条件

1. 只能复用内容相同且模型状态等价的前缀。
2. 共享物理块必须受引用/写保护，不可一个请求释放后另一个仍引用。
3. 淘汰 cached block 不应破坏运行请求。
4. FP8 scale 和 KV dtype 必须与命中缓存一致。
5. 混合模型当前必须 `prefix_backend=none`，因为 GDN/PLE 状态无法由 KV 重建。

## 6. KV 主机卸载

`KVOffloader`（`src/data/offload.py`）管理逻辑任务，`HostKVBackend`（`src/compute/offload.py`）管理真实 host buffer。

### 换出

淘汰已发布、可复用的满块 → 分配 host slot → H2D 的反向 D2H 拷贝 → 记录 token/hash 到 host 位置。

### 恢复

前缀命中 host 记录 → 准备 GPU 块 → `RestoreJob` 异步 H2D → Scheduler 将请求放在 `restoring` → `_poll_restores` 完成后再运行。

### 失败路径

- host 满：按实现淘汰或拒绝换出，不能覆盖仍被引用的数据。
- 没有足够 GPU 块：swap-in 暂不启动。
- 拷贝失败/对象销毁：必须让请求可重算或显式报错，不能永久卡在 restoring。

## 7. 显存估算

对每个 KV 层，每 token 的原始存储近似为：

\[
2\times num\_kv\_heads\times head\_dim\times bytes\_per\_element
\]

再乘 KV 层数、块容量和块大小。FP8 减少元素存储，但还需 scale、对齐、block table 和运行时 workspace。`gpu_memory_utilization` 只是预算策略，实际可用块还受模型权重、CUDA context、graph 和专家缓存影响。

专家 LRU 也占 HBM，GPU 验收必须在开启/关闭专家缓存两种情况下分别记录 KV 块数，避免 KV 自动扩张吞掉“卸载省出的显存”。

## 8. 测试定位与未决项

- `test_scheduler_cpu.py`：块分配、释放与调度。
- `test_offload.py`：host 账本和恢复。
- `test_hybrid_models.py`、`test_hybrid_parity.py`：混合层 KV 数量、slot 与分块续算。
- GPU 待测：FA2 paged、FP8 数值/带宽、异步 restore 的 stream 同步、前缀共享并发、长上下文 4090 显存。

CPU reference 的价值是发现索引和状态语义错误；它不能证明 Triton/FlashAttention kernel 在所有 shape 上正确或更快。
