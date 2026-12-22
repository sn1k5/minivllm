# RTX 4090 迁移与验收清单

## 1. 当前结论

开发环境是 CPU，当前没有真实 RTX 4090 运行记录。本文件是可执行验收计划，不是已完成报告。所有性能数字、显存数字和多卡结论都必须在目标机上实测后填写。

## 2. 环境冻结

记录：

```bash
nvidia-smi
python -V
python - <<'PY'
import torch, transformers
print('torch', torch.__version__, 'cuda', torch.version.cuda)
print('transformers', transformers.__version__)
print('cuda available', torch.cuda.is_available())
print('devices', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
PY
python -m pip freeze > /tmp/single-or-mini-vllm-freeze.txt
```

FlashAttention、Triton、PyTorch、CUDA 和驱动版本必须匹配。CUTLASS 扩展若需 nvcc，记录编译日志。不要使用开发机的 CPU PyTorch 环境直接推断 GPU 可运行。

## 3. 迁移顺序

### 阶段 A：dense 单卡

1. 使用小型 Qwen3 本地 checkpoint。
2. `enforce_eager=true`、Torch/FA2 分别跑固定 greedy prompt。
3. 验证 max_tokens、EOS、连续多请求和完成资源释放。
4. 再开启 CUDA Graph、torch.compile，一次只改一个变量。

### 阶段 B：MoE 单卡

1. `moe_backend=torch` 建立参考输出。
2. Triton/CUTLASS 分别对照 logits/文本。
3. 测空专家、热点专家、均匀路由、不同 top-k 和 batch。
4. 开 CUDA Graph，检查 workspace 复用与非法访问。

### 阶段 C：Qwen3-Next/Qwen4

1. 先 tiny/small 可用 checkpoint，再真实目标模型。
2. hybrid 保持配置层安全限制：无 prefix、无 n-gram、无 W8A16、无 recurrent swap、eager。
3. Qwen4 使用 Torch attention。
4. 比较完整 prefill、多个 chunk、decode 的长序列输出。
5. 用官方/参考实现记录 logits 或 hidden 误差，不能只看文本是否流畅。

### 阶段 D：专家卸载

1. 先关闭 offload，记录模型 HBM、KV 块数、吞吐。
2. 开启 offload，pin=false、prefetch=false 建立最简单基线。
3. 再分别开启 pin 和 copy stream。
4. capacity 取 1、2、4、8、0，记录 host RAM、峰值 HBM、hit/miss、bytes、stage 和吞吐。
5. 检查 `torch.stack` 峰值、锁内加载和 current-stream wait。

### 阶段 E：多卡

mini-vllm 专有：依次测试 TP=2、PP=2、TP×PP、EP、DP，不要一次开全部。

- TP：所有 rank 权重 shard、all-reduce/gather、采样 rank。
- PP：自定义/默认 layer range、首末 stage、hidden/residual、PLE token 传递。
- EP：全局到本地映射、全远端路由、通信与零输出。
- DP：独立副本、请求路由、CoreOutput trace 回传、关闭时序。
- 每步核对 rank trace 是否齐全，异常是否传播到 API。

## 4. 量化与缓存专项

| 用例 | 对照 | 必记指标 |
|---|---|---|
| W8A16 | 同模型 weight_quant=none | 分层误差、加载时间、HBM、tokens/s |
| KV FP8 | kv_cache_dtype=auto | 长上下文输出、KV 块数、attention 时间 |
| hash/radix | prefix_backend=none | 命中 token、TTFT、共享块释放 |
| KV offload | offload=off | swap/restore 次数、host RAM、抢占、ITL |
| n-gram | spec=none | 接受率、验证成本、tokens/s、输出一致性 |

## 5. 性能测量方法

- 先独立 dummy warmup，再提交被测请求，避免预热污染 TTFT。
- 固定 prompt len、output len、batch、温度和随机种子。
- greedy 用 `temperature=0`，输出比较更容易。
- 分开报告 prefill/decode，不只报总吞吐。
- 每用例多次运行，报告中位数和波动。
- 观测开启/关闭各测一次，量化 trace gather 和 JSONL 成本。
- 用 `torch.cuda.max_memory_allocated` 与 `nvidia-smi` 分别看 allocator 和进程显存。

## 6. 建议结果表

| 用例 | git revision | 模型/精度 | 并行 | 输入/输出/batch | TTFT | ITL | tokens/s | 峰值 HBM | host RAM | 结果 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| dense eager | 待填 | 待填 | 1 GPU | 待填 | 待填 | 待填 | 待填 | 待填 | - | 待测 |
| hybrid | 待填 | 待填 | 1 GPU | 待填 | 待填 | 待填 | 待填 | 待填 | - | 待测 |
| expert offload | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待测 |

## 7. 失败时回退顺序

CUDA 错误先关闭 compile/CUDA Graph，再切 Torch attention/Torch MoE，再关闭量化/offload，回到最小 eager dense。保留失败配置、完整 traceback、trace JSONL 和最小复现。不要通过增大测试容差或跳过失败用例来“完成验收”。
