timeline = [
    # 每一行代表某一分钟的聚合观测值，用来练习“服务指标”和“GPU 指标”对齐分析。
    {
        "time": "10:00",
        "ttft_ms": 180,
        "tpot_ms": 35,
        "tokens_per_s": 820,
        "queue_time_ms": 20,
        "gpu_util": 88,
        "sm_util": 82,
        "hbm_bw": 45,
        "gpu_mem": 72,
    },
    {
        "time": "10:01",
        "ttft_ms": 920,
        "tpot_ms": 40,
        "tokens_per_s": 780,
        "queue_time_ms": 680,
        "gpu_util": 42,
        "sm_util": 35,
        "hbm_bw": 25,
        "gpu_mem": 73,
    },
    {
        "time": "10:02",
        "ttft_ms": 220,
        "tpot_ms": 115,
        "tokens_per_s": 360,
        "queue_time_ms": 30,
        "gpu_util": 91,
        "sm_util": 48,
        "hbm_bw": 88,
        "gpu_mem": 84,
    },
    {
        "time": "10:03",
        "ttft_ms": 260,
        "tpot_ms": 52,
        "tokens_per_s": 610,
        "queue_time_ms": 40,
        "gpu_util": 93,
        "sm_util": 90,
        "hbm_bw": 50,
        "gpu_mem": 76,
    },
    {
        "time": "10:04",
        "ttft_ms": 700,
        "tpot_ms": 130,
        "tokens_per_s": 280,
        "queue_time_ms": 220,
        "gpu_util": 95,
        "sm_util": 55,
        "hbm_bw": 92,
        "gpu_mem": 96,
    },
]


def diagnose(row):
    # 先判断“排队高但 GPU 不忙”。
    # 这通常意味着瓶颈在 GPU 之前的 CPU / 调度 / 网络 / batching 环节。
    if row["queue_time_ms"] > 500 and row["gpu_util"] < 60:
        return "CPU scheduler/tokenizer/network or batching bottleneck; GPU is not fed enough work."

    # GPU 很忙且显存带宽高，通常说明算子在频繁搬运数据，
    # decode 阶段常见于 KV cache 读写占主导。
    if row["gpu_util"] > 85 and row["hbm_bw"] > 80 and row["tpot_ms"] > 100:
        return "Likely memory-bound decode or KV-cache pressure; inspect HBM and cache behavior."

    # GPU 很忙、SM 利用高、HBM 不高，更像“算得重”而不是“搬得多”。
    if row["gpu_util"] > 85 and row["sm_util"] > 80 and row["hbm_bw"] < 60:
        return "Likely compute-heavy kernels; inspect matmul/attention kernels with Nsight Compute."

    # 这个判断放在后面，是因为显存高压可能是更广义的背景问题，
    # 但前面几个条件能更直接指向当前主瓶颈类型。
    if row["gpu_mem"] > 90:
        return "GPU memory pressure; inspect KV cache size, concurrency, sequence length, and preemption."

    if row["ttft_ms"] > 600:
        return "High TTFT; inspect queue time, prefill cost, cold start, and prefix cache hit rate."

    return "No obvious single bottleneck from this window; inspect timeline and per-stage metrics."


headers = [
    "time",
    "ttft_ms",
    "tpot_ms",
    "tokens_per_s",
    "queue_time_ms",
    "gpu_util",
    "sm_util",
    "hbm_bw",
    "gpu_mem",
    "diagnosis",
]

# 这里直接打印成“宽表”，方便把单个时间窗口的多种信号并排看。
print(" | ".join(headers))
print("-" * 180)

for row in timeline:
    values = [
        row["time"],
        str(row["ttft_ms"]),
        str(row["tpot_ms"]),
        str(row["tokens_per_s"]),
        str(row["queue_time_ms"]),
        str(row["gpu_util"]),
        str(row["sm_util"]),
        str(row["hbm_bw"]),
        str(row["gpu_mem"]),
        diagnose(row),
    ]
    print(" | ".join(values))
