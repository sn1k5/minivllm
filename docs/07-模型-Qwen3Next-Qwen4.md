# Qwen3-Next / Qwen4 模型实现

## 1. 支持范围与入口

| 模型族 | 实现 | 结构 |
|---|---|---|
| Qwen3 | `models/qwen3.py` | dense full attention + SwiGLU |
| Qwen3-MoE | `models/qwen3_moe.py` | full attention + sparse MoE |
| Qwen3-Next | `models/qwen3_next.py` | GDN 与 full attention 混合，dense/MoE |
| Qwen4 | `models/qwen4.py` | GDN/full/indexed attention、hyper-connection，dense/MoE，可选 PLE |

`registry.py` 负责识别 `model_type`、提取 `text_config`、生成 layer types 和校验支持范围；`factory.py::create_model` 是唯一模型创建入口。Worker 不直接 import 所有模型并堆叠条件。

当前聚焦文本模型。多模态 checkpoint 名称可能带外层前缀，权重加载会归一化；这不等于视觉 encoder 和多模态生成已经实现。

## 2. 权重加载

源码：`models/weight_loading.py::load_hybrid_weights`。

处理规则包括：

1. 归一化模型前缀，解析 `model.layers.N` 的全局层号。
2. PP 下将全局层号映射到本 stage 的局部层。
3. 调用参数注册的 `weight_loader`，根据函数签名适配两参数/三参数 loader。
4. QKV、gate/up、shared expert 和专家 fused/分散布局分别转换。
5. 专家参数加载后登记到 `loaded` 集合，严格模式检查遗漏参数。

严格校验的价值是防止 shape 或名字不匹配时参数保持随机初始化却继续生成。测试使用官方 tiny `state_dict` 逐项加载并比较输出。

## 3. 请求私有状态

源码：`models/hybrid/state.py`。

- `LayerState`：一层的卷积、GDN recurrence、QSA/PLE 历史等。
- `ActiveSequence`：一个 seq_id 对应的全部层状态、位置和原始 token 历史。
- `RecurrentStateManager`：begin/get/release，按请求管理生命周期。

状态跨 prefill chunk 和 decode 保留。第二段 prefill 的 position 和 token history 必须承接第一段；完成后由 `Worker.release_states` 删除。KV reset 也必须清状态。

## 4. Gated DeltaNet（GDN）

源码：`models/hybrid/gated_delta.py`；投影：`hybrid/projections.py`。

### 4.1 投影与头布局

Qwen3-Next 的 QKVZ 不是普通 attention QKV：

- Q/K 按 key heads 分组。
- V/Z 按 value heads 组织；需要按官方 K-head→V-head 重复语义切分。
- BA 投影提供 beta 与 decay 相关参数。
- TP loader 必须按 head 切片，而不是简单按整个输出维平均切。

### 4.2 Causal depthwise convolution

卷积只处理 Q/K/V，不处理 Z。状态布局为 `[时间, 通道]`，depthwise  Conv 必须显式 `groups=channels`。分块时先拼接历史，再保存最后若干时间步，保证流式与一次性计算等价。

### 4.3 Recurrence

当前 `_causal_recurrence` 是 eager 参考实现，按时间步更新 delta rule 状态：

- Q/K 做 L2 normalization。
- Q 额外按 head dim 缩放。
- 输出 gate 使用 SiLU。
- 每个请求保存自己的 recurrent matrix，不能跨请求共享。

eager recurrence 便于正确性验证，但不是优化后的 chunked linear-attention kernel。GPU 性能验收应把它列为主要候选瓶颈。

## 5. Full attention 与 norm/RoPE

源码：`hybrid/attention.py::HybridAttention`、`hybrid/norms.py`、`hybrid/rotary.py`。

- Q/K RMSNorm 使用官方 zero-centered 语义。
- 输出投影保留官方 bias 配置。
- partial RoPE 只旋转指定维度，其余维度原样拼接。
- packed QKV 需要按实际 head 布局解包，再应用 RoPE/norm。
- full attention 将 KV 写入对应本地 KV layer id。

这些细节是早期数值偏差的主要来源；不能只看 `hidden_size` 相同就假设 norm 实现等价。

## 6. Qwen4 QSA / indexed attention

`SparseAttentionIndexer` 和 `IndexQKParallelLinear` 计算轻量索引分数；每个 query 选择 top-k 历史位置，再由 `layers/attention.py` 的稀疏 mask 路径执行 full KV attention。

需要区分：

- indexer 的 Q/K 不是主 attention 的 Q/K。
- top-k 必须包含允许可见的当前/因果位置。
- padded 或越界位置必须 mask。
- indexed attention 仍需要完整 KV cache，因此计入 KVPool 层数。
- TP 下 indexer 权重切分需与主 QKV 分头语义一致。

Qwen4 当前强制 Torch attention，以明确支持该稀疏 mask；不能直接假设 FA2 paged kernel 等价支持。

## 7. Qwen4 MLP、MoE 与 shared expert

`Qwen4MLP` 使用：

\[
SiLU(gate(x))\odot up(x)
\]

不是 ReLU²。MoE 层复用 `SparseMoeBlock`，router 选择 top-k experts；可配置 shared expert。融合权重内部采用 `up|gate` 顺序，而 HF checkpoint 可能是另一种拼接顺序，`_normalize_fused_weight` 与映射规则负责转换。

TP/EP 下 shared expert 与 routed experts 的切分维度不同，文档与 loader 必须分别审查。

## 8. Hyper-connection

源码：`models/hyperconnection.py::GatedResidual`。

Qwen4 使用多 stream residual。内部扁平布局为：

\[
[tokens,\ hc\_count\times hidden\_size]
\]

attention 与 MLP 各自使用官方对应的 `attn_hyper_connection`、`mlp_hyper_connection` 参数。mixer 负责 stream 间组合、主分支输入和 gated residual 输出。

参数名若写错，PyTorch 不会自动报错，模型会静默使用随机值；因此官方 state_dict 严格映射和数值对照不可省略。

## 9. PLE（Per-Layer Embedding）

源码：`models/hybrid/per_layer_embedding.py`。

### 9.1 N-gram hash embedding

`NGramEmbedding` 对 token 历史构造 n-gram，使用 SplitMix64 风格哈希、多个素数表空间和 embedding 组合。`ngram_size`、`heads_per_ngram`、vocab base 和整除规则均来自 config，不可硬编码。

### 9.2 注入位置与层号

PLE 模块位于官方对应的 `model.layers.N.ple`，在相应 decoder layer 执行前注入。`ple_layer_ids` 按官方 `layer_idx + 1` 语义解释；这是防止 off-by-one 的关键。

### 9.3 门控与卷积

PLE 包含门控和膨胀 depthwise causal convolution。`ActiveSequence` 保存 token history 与各 PLE 层卷积历史；分块 prefill 必须续接历史。Qwen4-MoE+PLE 测试同时比较官方输出与两段 prefill 的最后两个 token。

## 10. 数值验证

`tests/unit/test_hybrid_parity.py` 从 Transformers 官方类构造 tiny config/权重，本地模型加载同一 state_dict，在相同 token 上比较输出。最近观测：

| 用例 | 最大绝对误差量级 |
|---|---:|
| Qwen3-Next dense | 约 \(2.98\times10^{-8}\) |
| Qwen3-Next MoE | 约 \(2.98\times10^{-8}\) |
| Qwen4 dense hidden state | 约 \(1.49\times10^{-8}\) |
| Qwen4-MoE，无 PLE | 约 \(2.98\times10^{-8}\) |
| Qwen4-MoE + PLE | 约 \(1.19\times10^{-7}\) |

这些结果来自 float32 tiny CPU 对照，证明实现语义接近官方参考，不证明大模型、FP16/BF16、TP/PP 或 CUDA kernel 的误差与稳定性。

## 11. 显式限制

配置层对 hybrid 模型当前强制/拒绝：

- `prefix_backend=none`。
- `spec_algorithm=none`。
- 禁止 recurrent-state swap。
- `weight_quant=none`。
- 强制 eager；Qwen4 使用 Torch attention。

这些限制是为了避免静默错误。后续解除任一项前，需要新增状态快照、回滚或对应 kernel 测试，而不是只删除校验。

## 12. 建议审查顺序

1. `registry.py`：层类型和模型族是否正确。
2. `state.py`：请求状态生命周期。
3. `qwen3_next.py`/`qwen4.py`：decoder 组合顺序。
4. `hybrid/`：GDN、attention、PLE 的数学。
5. `weight_loading.py`：checkpoint 名称与布局。
6. 两个 hybrid 测试：先自洽分块，再官方数值对照。
