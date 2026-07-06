CASES = [
    # 每个 case 都是一个“症状切片”，不追求完全真实，
    # 目的是训练看到指标后能快速形成排障假设。
    {
        "name": "high_ttft_queue_pressure",
        "ttft_ms": 950,
        "tpot_ms": 42,
        "tokens_per_s": 760,
        "queue_time_ms": 710,
        "gpu_util": 38,
        "sm_util": 30,
        "hbm_bw": 22,
        "gpu_mem": 70,
        "cache_hit_rate": 0.65,
    },
    {
        "name": "high_tpot_memory_bound_decode",
        "ttft_ms": 210,
        "tpot_ms": 135,
        "tokens_per_s": 310,
        "queue_time_ms": 25,
        "gpu_util": 93,
        "sm_util": 48,
        "hbm_bw": 91,
        "gpu_mem": 86,
        "cache_hit_rate": 0.82,
    },
    {
        "name": "low_tokens_gpu_busy",
        "ttft_ms": 260,
        "tpot_ms": 90,
        "tokens_per_s": 280,
        "queue_time_ms": 35,
        "gpu_util": 96,
        "sm_util": 88,
        "hbm_bw": 52,
        "gpu_mem": 78,
        "cache_hit_rate": 0.89,
    },
    {
        "name": "gpu_low_but_queue_high",
        "ttft_ms": 820,
        "tpot_ms": 55,
        "tokens_per_s": 420,
        "queue_time_ms": 620,
        "gpu_util": 45,
        "sm_util": 36,
        "hbm_bw": 28,
        "gpu_mem": 62,
        "cache_hit_rate": 0.90,
    },
    {
        "name": "memory_pressure",
        "ttft_ms": 540,
        "tpot_ms": 118,
        "tokens_per_s": 260,
        "queue_time_ms": 160,
        "gpu_util": 94,
        "sm_util": 58,
        "hbm_bw": 87,
        "gpu_mem": 97,
        "cache_hit_rate": 0.55,
    },
]


def add(result, hypothesis, verify):
    # 把“现象 -> 假设 -> 验证动作”整理成统一结构，便于扩展成 playbook。
    result.append({"hypothesis": hypothesis, "verify": verify})


def diagnose(case):
    result = []

    # 先按用户直接感知最强的延迟问题切入：TTFT。
    if case["ttft_ms"] > 700:
        add(
            result,
            "TTFT is high; request may be waiting before first token.",
            "Check queue_time, scheduler waiting requests, tokenizer latency, and prefill latency.",
        )

    # queue 高但 GPU 低，说明请求堵在 GPU 前面。
    if case["queue_time_ms"] > 500 and case["gpu_util"] < 60:
        add(
            result,
            "Requests are queued while GPU is under-utilized.",
            "Inspect API server limits, scheduler loop, tokenizer CPU cost, batching policy, and synchronization points.",
        )

    # TPOT 高对应“已经开始输出了，但每个 token 很慢”。
    if case["tpot_ms"] > 100:
        add(
            result,
            "TPOT is high; decode path is slow.",
            "Check decode batch shape, KV cache read/write cost, sampling overhead, and per-token timeline.",
        )

    # HBM 高常用于识别 memory-bound 特征。
    if case["gpu_util"] > 85 and case["hbm_bw"] > 80:
        add(
            result,
            "GPU is busy and HBM bandwidth is high; workload may be memory-bound.",
            "Use Nsight Compute on attention/KV-cache kernels and inspect sequence length, cache layout, and HBM throughput.",
        )

    # SM 高而 HBM 不高，更接近 compute-bound。
    if case["gpu_util"] > 85 and case["sm_util"] > 80 and case["hbm_bw"] < 65:
        add(
            result,
            "GPU is busy with high SM utilization; compute-heavy kernels may dominate.",
            "Inspect matmul/attention kernel efficiency, Tensor Core usage, dtype, and batch shape.",
        )

    if case["tokens_per_s"] < 350 and case["gpu_util"] > 85:
        add(
            result,
            "Token throughput is low while GPU is busy.",
            "Compare SM/HBM/communication metrics and inspect whether kernels are efficient or memory-bound.",
        )

    if case["gpu_mem"] > 90:
        add(
            result,
            "GPU memory pressure is high.",
            "Check KV cache usage, max sequence length, concurrency, preemption/recompute, and cache hit rate.",
        )

    # prefix cache / prompt cache 命中差，会放大 prefill 成本与显存浪费。
    if case["cache_hit_rate"] < 0.70:
        add(
            result,
            "Cache hit rate is low.",
            "Inspect prefix reuse, prompt distribution, cache eviction, and whether prefix caching is enabled.",
        )

    if not result:
        add(
            result,
            "No single dominant cause from this snapshot.",
            "Align service metrics, profiler timeline, and GPU metrics over time instead of relying on one sample.",
        )

    return result


for case in CASES:
    print(f"\nCASE: {case['name']}")
    # 先打印原始症状，再打印解释，模拟真实值班时“先看 dashboard 再下判断”的过程。
    print(
        "metrics: "
        f"ttft={case['ttft_ms']}ms, "
        f"tpot={case['tpot_ms']}ms, "
        f"tokens/s={case['tokens_per_s']}, "
        f"queue={case['queue_time_ms']}ms, "
        f"gpu={case['gpu_util']}%, "
        f"sm={case['sm_util']}%, "
        f"hbm={case['hbm_bw']}%, "
        f"mem={case['gpu_mem']}%, "
        f"cache_hit={case['cache_hit_rate']:.2f}"
    )

    for index, item in enumerate(diagnose(case), start=1):
        print(f"{index}. hypothesis: {item['hypothesis']}")
        print(f"   verify: {item['verify']}")
