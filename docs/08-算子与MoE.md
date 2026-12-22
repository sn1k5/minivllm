# 算子、Attention 与 MoE 后端

## 1. 设计原则

每个算子优先定义数学语义、输入 shape、dtype、设备和同步边界，再选择快路径。CPU/Torch reference 用于证明语义，Triton/CUDA/CUTLASS 用于性能；二者不能相互替代验收。

## 2. 基础层

| 算子 | 源码 | 语义/注意点 |
|---|---|---|
| Linear/TP Linear | `compute/layers/linear.py` | replicated、column、row、QKV、merged gate/up；权重 loader 与分片绑定 |
| Embedding/LM head | `layers/vocab_parallel.py` | 词表 padding、TP 分片、logits gather |
| RMSNorm | `layers/layernorm.py`、`layers/ops.py` | 普通 RMSNorm、fused add+norm |
| Hybrid RMSNorm | `models/hybrid/norms.py` | zero-centered/grouped/channel 变体 |
| SiLU-and-mul | `layers/activation.py`、`layers/ops.py` | 将输入最后一维分成两半；CPU 使用 Torch，GPU 可用 FlashInfer |
| RoPE | `layers/rotary.py`、`hybrid/rotary.py` | 标准与 partial rotary，位置必须跨 chunk 连续 |

`ops.py` 的 fake/meta 函数服务 `torch.compile` 注册，必须给出正确输出 shape/dtype，否则编译期形状推导与运行时可能不一致。

## 3. Attention

源码：`compute/layers/attention.py`。

### 3.1 上下文对象

- `AttnInputs`：slot mapping、cu_seqlens、block table、最大长度和 prefill 标志。
- `AttnMetadata`：KV cache 与可选 KV scale。
- `attention_context`：短期设置本步元数据，避免每个模型层重复传一批相同参数。
- `set_attention_backend`：选择 auto/fa2/torch；Qwen4 配置强制 torch。

上下文是请求步级临时状态，不应保存跨请求可变数据；嵌套/异常退出后必须恢复。

### 3.2 Torch reference

`_torch_attention` 按 batch 变长边界构造 Q/K/V，执行 causal attention。QSA 时增加 top-k mask，禁止未选中或未来位置参与 softmax。padding 区只用于对齐，输出必须 unpack 回原 token 数。

### 3.3 FlashAttention

FA2 paged 路径面向 GPU 高吞吐，依赖正确的 block table、slot 和 cache shape。CPU hybrid parity 不覆盖该路径；GPU 验收需比较 prefill、decode、不同 head dim、GQA 和长序列。

## 4. KV 算子

`kv_ops.py` 包括普通 store、FP8 store、FP8 gather 和 padded gather。Triton 在 CPU 环境可导入失败或不能启动，因此公共入口根据设备选择 `kv_reference.py`。

审查重点：cache 的层维是否在外部已选择、slot dtype 是否整型、scale 按 head/channel 还是 tensor、空 batch 是否直接返回、padded 输出有效长度从哪里来。

## 5. MoE 路由

源码：`src/moe/block.py`。

1. router linear 产生 expert logits。
2. `route_experts` 选择每个 token 的 top-k。
3. 按配置归一化 top-k 权重。
4. routed experts 与可选 shared expert 分别计算并合并。

router 的 expert id 是全局语义；进入本地 Experts 前可能需要 EP 映射或 offload pack 重映射。不能在 router 层就把 id 当本地数组下标。

## 6. Experts 与权重布局

源码：`src/moe/experts.py::Experts`。

- `local_expert_range` 计算 EP 本 rank 的全局专家区间。
- `make_expert_map` 构造全局到本地/远端的映射。
- `_normalize_fused_weight` 统一 HF 与 fused 内部布局。
- CUTLASS 路径内部使用 `up|gate` 拼接；Torch reference 必须按同一约定读取。

所有远端专家路由（本地 id 为 `-1`）必须产生空本地输入和零输出，不能把 `-1` 交给 Python 索引而误用最后一个专家。

## 7. 后端选择

源码：`src/moe/parallel.py::resolve_moe_backend`。

| 后端 | 入口 | 适用 |
|---|---|---|
| torch | `moe/fused.py::torch_moe_forward` | CPU 参考、后端数值对照、小规模正确性 |
| cutlass | `moe/fused.py::_cutlass` + `kernels/cuda.py` | 支持架构/编译环境上的 GPU fused MoE |
| triton | `moe/kernels/triton.py::forward` | 可移植 GPU kernel 路径 |
| auto | `resolve_moe_backend` | 根据 SM、扩展和 Triton 可用性选择 |

auto 是可运行性策略，不保证所有模型最快。真实选择需在 4090 上以相同 batch、expert 数和精度 benchmark。

## 8. Fused MoE 的数据流

典型步骤：按 expert 对 token 分组/对齐 → 第一段 gate/up GEMM → SiLU-and-mul → 第二段 down GEMM → 按路由权重求和。`fused.py` 和 kernel 模块复用 scratch workspace，减少 decode/CUDA Graph 中的重复分配。

潜在风险：

- token 顺序与原始 request/query 顺序映射错误。
- top-k 权重归一化重复执行。
- shared expert 被错误纳入 top-k 归一化。
- 空专家、全远端专家、重复专家 id 处理错误。
- scratch 在异步 stream 未完成时被另一批覆盖。

## 9. 测试定位

- `test_moe_unit.py`：后端配置与基础 MoE 单元。
- `test_expert_offload.py`：Torch backend、EP 空路由、重复路由和 pack 权重。
- `test_hybrid_parity.py`：官方 Qwen3-Next/Qwen4 MoE 数值。
- `tests/gpu/test_moe_kernel.py`：GPU kernel。
- `tests/gpu/test_moe_cudagraph.py`：workspace 与 graph。
- `tests/distributed/test_moe_parallel.py`：TP/EP 组合，需真实多卡环境。

## 10. 性能审查建议

分阶段记录 route、pack/H2D、GEMM1、activation、GEMM2、sum，而不是只看总 MoE 时间。专家卸载时尤其要拆分“计算耗时”和“等待权重耗时”，否则无法判断瓶颈是 cache miss 还是 GPU kernel。
