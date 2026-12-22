"""minivllm 统一入口 — FlashAttention + CUDA Graph + Continuous Batching + MoE EP。

用法:
    python run.py                                    # 单条推理（使用 config.yaml）
    python run.py --eager                            # 强制 eager（关闭 Decode CUDA Graph）
    python run.py --cg                               # 启用 Decode CUDA Graph
    python run.py --compile                          # 启用 prefill torch.compile
    python run.py --no-compile                       # 关闭 prefill torch.compile
    python run.py --batch                            # 批量推理演示
    python run.py --model ~/huggingface/Qwen1.5-MoE-A2.7B --tp 2 --ep
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.run_utils import (  # noqa: E402
    cuda_sync,
    drain_engine,
    handle_hub_cli,
    load_config,
    merge_cli,
    print_bench_report,
    warmup_engine,
)

from src import Engine, EngineConfig, SamplingParams  # noqa: E402
from model_hub import resolve_model_path  # noqa: E402

DEFAULTS = {
    "model": "Qwen3-0.6B",
    "prompt": "Hello, my name is",
    "max_new_tokens": 200,
    "temperature": 0.9,
    "top_p": 0.95,
    "top_k": 20,
    "enforce_eager": True,
    "torch_compile": False,
    "compile_mode": "reduce-overhead",
    "compile_dynamic": True,
    "dtype": "auto",
    "context_len": 4096,
    "max_num_seqs": 256,
    "max_num_batched_tokens": 8192,
    "mix_prefill_decode": True,
    "kvcache_block_size": 256,
    "prefix_backend": "hash",
    "gpu_memory_utilization": 0.9,
    "num_kvcache_blocks": 0,
    "tp_size": 1,
    "pp_size": 1,
    "dp_size": 1,
    "pp_layer_counts": None,
    "device_ids": None,
    "nccl_port": 29500,
    "master_addr": "127.0.0.1",
    "master_port": 29500,
    "nccl_ifname": "",
    "enable_ep": False,
    "moe_backend": "auto",
    "expert_offload_enable": False,
    "expert_offload_cache_size": 8,
    "expert_offload_pin_memory": True,
    "expert_offload_prefetch": True,
    "observability_enable": True,
    "trace_capacity": 8192,
    "trace_jsonl": None,
    "attention_backend": "auto",
    # KV offload（仅 tp=pp=1）
    "offload_enable": False,
    "offload_host_blocks": 512,
    # 调度策略
    "preemption_mode": "auto",
    "swap_threshold_tokens": 512,
    "priority_enable": False,
    "adaptive_budget_enable": False,
    "adaptive_budget_min": 512,
    "adaptive_budget_alpha": 0.5,
    "admission_policy": "default",
    "admission_gen_estimate": 256,
    # 投机解码
    "spec_algorithm": "none",
    "spec_num_draft_tokens": 4,
    "spec_ngram_window": 3,
    # 量化
    "weight_quant": "none",
    "kv_cache_dtype": "auto",
}


def _make_engine(cfg: dict) -> Engine:
    model_path = resolve_model_path(cfg["model"])
    print(f"Loading {model_path} ...")
    return Engine(
        EngineConfig(
            model=str(model_path),
            enforce_eager=cfg["enforce_eager"],
            torch_compile=cfg["torch_compile"],
            compile_mode=cfg["compile_mode"],
            compile_dynamic=cfg["compile_dynamic"],
            dtype=cfg["dtype"],
            context_len=cfg["context_len"],
            max_num_seqs=cfg["max_num_seqs"],
            max_num_batched_tokens=cfg["max_num_batched_tokens"],
            mix_prefill_decode=cfg["mix_prefill_decode"],
            kvcache_block_size=cfg["kvcache_block_size"],
            prefix_backend=cfg["prefix_backend"],
            gpu_memory_utilization=cfg["gpu_memory_utilization"],
            num_kvcache_blocks=cfg["num_kvcache_blocks"],
            tp_size=cfg["tp_size"],
            pp_size=cfg["pp_size"],
            dp_size=cfg["dp_size"],
            pp_layer_counts=cfg["pp_layer_counts"],
            device_ids=cfg["device_ids"],
            nccl_port=cfg["nccl_port"],
            master_addr=cfg["master_addr"],
            master_port=cfg["master_port"],
            nccl_ifname=cfg["nccl_ifname"],
            enable_ep=bool(cfg.get("enable_ep", False)),
            moe_backend=cfg.get("moe_backend", "auto"),
            expert_offload_enable=bool(cfg.get("expert_offload_enable", False)),
            expert_offload_cache_size=int(cfg.get("expert_offload_cache_size", 8)),
            expert_offload_pin_memory=bool(cfg.get("expert_offload_pin_memory", True)),
            expert_offload_prefetch=bool(cfg.get("expert_offload_prefetch", True)),
            observability_enable=bool(cfg.get("observability_enable", True)),
            trace_capacity=int(cfg.get("trace_capacity", 8192)),
            trace_jsonl=cfg.get("trace_jsonl"),
            attention_backend=cfg.get("attention_backend", "auto"),
            offload_enable=bool(cfg.get("offload_enable", False)),
            offload_host_blocks=int(cfg.get("offload_host_blocks", 512)),
            preemption_mode=cfg.get("preemption_mode", "auto"),
            swap_threshold_tokens=int(cfg.get("swap_threshold_tokens", 512)),
            priority_enable=bool(cfg.get("priority_enable", False)),
            adaptive_budget_enable=bool(cfg.get("adaptive_budget_enable", False)),
            adaptive_budget_min=int(cfg.get("adaptive_budget_min", 512)),
            adaptive_budget_alpha=float(cfg.get("adaptive_budget_alpha", 0.5)),
            admission_policy=cfg.get("admission_policy", "default"),
            admission_gen_estimate=int(cfg.get("admission_gen_estimate", 256)),
            spec_algorithm=cfg.get("spec_algorithm", "none"),
            spec_num_draft_tokens=int(cfg.get("spec_num_draft_tokens", 4)),
            spec_ngram_window=int(cfg.get("spec_ngram_window", 3)),
            weight_quant=cfg.get("weight_quant", "none"),
            kv_cache_dtype=cfg.get("kv_cache_dtype", "auto"),
        )
    )


def _warmup(engine: Engine, prompt_lens: list[int]) -> float:
    warm_sp = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
    return warmup_engine(
        prompt_lens,
        add_request=engine.add_request,
        drain=lambda: drain_engine(engine.has_unfinished, engine.step),
        sync=cuda_sync,
        sampling_params=warm_sp,
    )


def run_single(cfg: dict) -> None:
    """单条推理：等长 dummy 先编译再录图，第三条起才计时。"""
    engine = _make_engine(cfg)
    prompt = cfg["prompt"]
    token_ids = (
        list(prompt) if isinstance(prompt, list) else engine.tokenizer.encode(prompt)
    )
    warmup_s = _warmup(engine, [len(token_ids)])

    sp = SamplingParams(
        temperature=cfg["temperature"],
        top_p=cfg["top_p"],
        top_k=cfg["top_k"],
        max_tokens=cfg["max_new_tokens"],
    )
    seq = engine.add_request(token_ids, sp)

    cuda_sync()
    t0 = time.perf_counter()
    t_first = None
    while not seq.is_finished:
        engine.step()
        if t_first is None and seq.num_completion_tokens > 0:
            cuda_sync()
            t_first = time.perf_counter()
    cuda_sync()
    t_end = time.perf_counter()

    completion = seq.token_ids[seq.num_prompt_tokens :]
    text = engine.tokenizer.decode(completion)
    print(f"Prompt: {prompt}")
    print(f"{prompt}{text}")
    print_bench_report(
        (t_first - t0) if t_first is not None else None,
        len(completion),
        t_end - t0,
        decode_s=(t_end - t_first) if t_first is not None else None,
        warmup_s=warmup_s,
    )


def run_batch(cfg: dict) -> None:
    """批量推理：按各 prompt 等长 dummy 预热后计时。"""
    engine = _make_engine(cfg)
    prompts = [
        "Hello, my name is",
        "Once upon a time",
        "The capital of France is",
        "In machine learning,",
    ]
    encoded = [engine.tokenizer.encode(p) for p in prompts]
    warmup_s = _warmup(engine, [len(ids) for ids in encoded])

    sp = SamplingParams(temperature=0.0, max_tokens=cfg["max_new_tokens"])
    seqs = [engine.add_request(ids, sp) for ids in encoded]

    cuda_sync()
    t0 = time.perf_counter()
    t_first = None
    while engine.has_unfinished():
        engine.step()
        if t_first is None and any(s.num_completion_tokens > 0 for s in seqs):
            cuda_sync()
            t_first = time.perf_counter()
    cuda_sync()
    t_end = time.perf_counter()

    n = 0
    for p, seq in zip(prompts, seqs):
        ids = seq.token_ids[seq.num_prompt_tokens :]
        n += len(ids)
        print(f"\n>>> {p}\n{engine.tokenizer.decode(ids)}")
    print_bench_report(
        (t_first - t0) if t_first is not None else None,
        n,
        t_end - t0,
        decode_s=(t_end - t_first) if t_first is not None else None,
        warmup_s=warmup_s,
    )
    print(f"Batch:  {len(prompts)} reqs, {n} completion tokens")


def main() -> None:
    p = argparse.ArgumentParser(
        description="minivllm FlashAttention + CUDA Graph + Continuous Batching + MoE EP"
    )
    p.add_argument("--config", default=None, help="YAML 配置文件路径")
    p.add_argument("--model", default=None)
    p.add_argument("--prompt", default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    cg_group = p.add_mutually_exclusive_group()
    cg_group.add_argument("--cg", action="store_true", help="启用 Decode CUDA Graph")
    cg_group.add_argument(
        "--eager", action="store_true", help="强制 eager 模式（关闭 Decode CUDA Graph）"
    )
    compile_group = p.add_mutually_exclusive_group()
    compile_group.add_argument(
        "--compile", action="store_true", help="启用 prefill torch.compile"
    )
    compile_group.add_argument(
        "--no-compile", action="store_true", help="关闭 prefill torch.compile"
    )
    p.add_argument("--compile-mode", choices=("default", "reduce-overhead", "max-autotune"),
                   default=None)
    p.add_argument("--compile-dynamic", action="store_true",
                   help="符号形状（一次编译覆盖任意长度，避免按长度重编译）")
    p.add_argument("--no-compile-dynamic", action="store_true",
                   help="固定形状重放（仅离线固定长度；新长度会重编译）")
    p.add_argument("--prefix-backend", choices=("none", "hash", "radix"), default=None)
    p.add_argument("--max-num-seqs", type=int, default=None)
    p.add_argument("--tp", type=int, default=None, help="张量并行度（机内多卡）")
    p.add_argument("--pp", type=int, default=None, help="流水线并行度（跨机/多卡）")
    p.add_argument("--dp", type=int, default=None, help="数据并行副本数（多卡吞吐）")
    p.add_argument(
        "--ep",
        action="store_true",
        help="MoE expert parallel：在现有 TP ranks 上切 expert，不扩大 world",
    )
    p.add_argument(
        "--moe-backend",
        choices=("auto", "cutlass", "triton", "torch"),
        default=None,
        help="fused MoE 后端（auto=SM89+ cutlass，否则 Triton）",
    )
    p.add_argument(
        "--expert-offload",
        action="store_true",
        help="CPU 保存全量专家，GPU 使用有界 LRU 缓存",
    )
    p.add_argument("--expert-cache-size", type=int, default=None,
                   help="每层本地专家的 GPU 缓存容量；0=全量常驻")
    p.add_argument("--trace-jsonl", default=None, help="可选全链路 trace JSONL 输出路径")
    # ---- KV offload / 调度策略 ----
    p.add_argument("--offload", action="store_true",
                   help="KV offload：淘汰满块换出到主机内存（tp=pp=1）")
    p.add_argument("--preemption", choices=("auto", "recompute", "swap"), default=None,
                   help="抢占模式（auto 按成本模型选择，swap 依赖 --offload）")
    p.add_argument("--priority", action="store_true",
                   help="启用 SLO 优先级调度（请求可带 priority/deadline_s）")
    p.add_argument("--adaptive-budget", action="store_true",
                   help="chunked prefill token 预算随 decode 压力自适应")
    p.add_argument("--admission", choices=("default", "conservative"), default=None,
                   help="conservative：按整生命周期页需求预估准入")
    # ---- 投机解码 ----
    p.add_argument("--spec", choices=("none", "ngram"), default=None,
                   help="投机解码（ngram：无需 draft 模型，仅 greedy）")
    p.add_argument("--spec-draft-tokens", type=int, default=None,
                   help="每步最多验证的草稿 token 数")
    # ---- 量化 ----
    p.add_argument("--weight-quant", choices=("none", "w8a16"), default=None,
                   help="W8A16 在线权重量化（Triton dequant GEMM）")
    p.add_argument("--kv-dtype", choices=("auto", "fp8"), default=None,
                   help="KV cache 精度（fp8 显存减半）")
    p.add_argument(
        "--pp-layer-counts",
        type=str,
        default=None,
        help="不均分 PP 每 stage 层数（逗号分隔，如 12,28）",
    )
    p.add_argument(
        "--device-ids",
        type=str,
        default=None,
        help="逗号分隔 GPU 映射（如 1,0）；长度应为 dp×tp×pp",
    )
    p.add_argument("--batch", action="store_true", help="运行批量推理演示")
    p.add_argument("--download", action="store_true")
    p.add_argument("--list", action="store_true")
    args = p.parse_args()

    if handle_hub_cli(args):
        return

    config_path = Path(args.config) if args.config else HERE / "config.yaml"
    cfg = load_config(config_path, DEFAULTS)
    merge_cli(
        cfg,
        args,
        ("model", "prompt", "max_new_tokens", "temperature", "top_p", "top_k", "prefix_backend", "max_num_seqs"),
    )
    if args.tp is not None:
        cfg["tp_size"] = args.tp
    if args.pp is not None:
        cfg["pp_size"] = args.pp
    if args.dp is not None:
        cfg["dp_size"] = args.dp
    if args.pp_layer_counts is not None:
        cfg["pp_layer_counts"] = [int(x) for x in args.pp_layer_counts.split(",")]
    if args.device_ids is not None:
        cfg["device_ids"] = [int(x) for x in args.device_ids.split(",")]
    if args.cg:
        cfg["enforce_eager"] = False
    if args.eager:
        cfg["enforce_eager"] = True
    if args.compile:
        cfg["torch_compile"] = True
    if args.no_compile:
        cfg["torch_compile"] = False
    if args.compile_mode:
        cfg["compile_mode"] = args.compile_mode
    if args.compile_dynamic:
        cfg["compile_dynamic"] = True
    if args.no_compile_dynamic:
        cfg["compile_dynamic"] = False
    if args.ep:
        cfg["enable_ep"] = True
    if args.moe_backend is not None:
        cfg["moe_backend"] = args.moe_backend
    if args.expert_offload:
        cfg["expert_offload_enable"] = True
    if args.expert_cache_size is not None:
        cfg["expert_offload_cache_size"] = args.expert_cache_size
    if args.trace_jsonl is not None:
        cfg["trace_jsonl"] = args.trace_jsonl
    if args.offload:
        cfg["offload_enable"] = True
    if args.preemption is not None:
        cfg["preemption_mode"] = args.preemption
    if args.priority:
        cfg["priority_enable"] = True
    if args.adaptive_budget:
        cfg["adaptive_budget_enable"] = True
    if args.admission is not None:
        cfg["admission_policy"] = args.admission
    if args.spec is not None:
        cfg["spec_algorithm"] = args.spec
    if args.spec_draft_tokens is not None:
        cfg["spec_num_draft_tokens"] = args.spec_draft_tokens
    if args.weight_quant is not None:
        cfg["weight_quant"] = args.weight_quant
    if args.kv_dtype is not None:
        cfg["kv_cache_dtype"] = args.kv_dtype

    if args.batch:
        run_batch(cfg)
    else:
        run_single(cfg)


if __name__ == "__main__":
    main()
