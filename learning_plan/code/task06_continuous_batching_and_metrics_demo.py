from dataclasses import dataclass, field
from math import ceil
from typing import Optional


@dataclass
class Request:#请求
    req_id: str #请求id
    prompt_len: int #提示符长度
    target_new_tokens: int #目标新token数量
    arrival_time: int
    admitted_time: Optional[int] = None
    prefill_start_time: Optional[int] = None
    first_token_time: Optional[int] = None
    finish_time: Optional[int] = None
    generated_tokens: int = 0
    prefill_remaining_ticks: int = 0
    token_times: list[int] = field(default_factory=list)

    @property
    def cache_tokens(self) -> int:
        # Prefill writes prompt KV. Decode appends KV for generated tokens that
        # are fed back as input. The newest sampled token is not cached until the
        # next decode step needs it.
        return self.prompt_len + max(0, self.generated_tokens - 1)

    @property
    def max_cache_tokens(self) -> int:
        # Admission reserves the peak KV footprint this request can reach.
        # Real engines may allocate lazily and preempt; reservation keeps this
        # teaching simulator simple and prevents overcommit deadlocks.
        return self.prompt_len + max(0, self.target_new_tokens - 1)


class TinyServingEngine:
    def __init__(
        self,
        requests: list[Request],
        max_kv_tokens: int,
        max_decode_batch_size: int,
        prefill_tokens_per_tick: int,
    ) -> None:
        self.time = 0
        self.pending = sorted(requests, key=lambda req: req.arrival_time)
        self.waiting: list[Request] = []
        self.prefill_queue: list[Request] = []
        self.decode_active: list[Request] = []
        self.completed: list[Request] = []
        self.timeline: list[dict[str, object]] = []

        self.max_kv_tokens = max_kv_tokens
        self.max_decode_batch_size = max_decode_batch_size
        self.prefill_tokens_per_tick = prefill_tokens_per_tick
        self.total_output_tokens = 0

    def used_kv_tokens(self) -> int:
        # 实际已写入 cache 的 token 数。
        active = self.prefill_queue + self.decode_active
        return sum(req.cache_tokens for req in active)

    def reserved_kv_tokens(self) -> int:
        # 为了简化教学，这里按“未来峰值”预留空间，不做复杂抢占。
        active = self.prefill_queue + self.decode_active
        return sum(req.max_cache_tokens for req in active)

    def _arrive(self, event: dict[str, object]) -> None:
        arrivals: list[str] = event["arrivals"]  # type: ignore[assignment]
        while self.pending and self.pending[0].arrival_time <= self.time:
            req = self.pending.pop(0)
            self.waiting.append(req)
            arrivals.append(req.req_id)

    def _admit(self, event: dict[str, object]) -> None:
        admitted: list[str] = event["admitted"]  # type: ignore[assignment]
        still_waiting: list[Request] = []

        for req in self.waiting:
            # 只有在“预留后仍不超上限”时才准入，模拟 KV 容量约束。
            if self.reserved_kv_tokens() + req.max_cache_tokens <= self.max_kv_tokens:
                req.admitted_time = self.time
                req.prefill_remaining_ticks = ceil(
                    req.prompt_len / self.prefill_tokens_per_tick
                )
                self.prefill_queue.append(req)
                admitted.append(req.req_id)
            else:
                still_waiting.append(req)

        self.waiting = still_waiting

    def _decode_step(self, event: dict[str, object]) -> None:
        decode_batch: list[str] = event["decode_batch"]  # type: ignore[assignment]
        completed: list[str] = event["completed"]  # type: ignore[assignment]

        current_batch: list[Request] = []

        for req in self.decode_active:
            if len(current_batch) >= self.max_decode_batch_size:
                break
            current_batch.append(req)

        # continuous batching 的关键：每个 tick 从活跃 decode 请求里取一批，
        # 每个请求都只前进一步，而不是某一个请求独占到底。
        for req in current_batch:
            req.generated_tokens += 1
            req.token_times.append(self.time)
            self.total_output_tokens += 1
            decode_batch.append(req.req_id)

            if req.generated_tokens >= req.target_new_tokens:
                req.finish_time = self.time
                self.completed.append(req)
                completed.append(req.req_id)

        self.decode_active = [
            req for req in self.decode_active if req.finish_time is None
        ]

    def _prefill_step(self, event: dict[str, object]) -> None:
        first_tokens: list[str] = event["first_tokens"]  # type: ignore[assignment]
        completed: list[str] = event["completed"]  # type: ignore[assignment]

        if not self.prefill_queue:
            return

        req = self.prefill_queue[0]
        if req.prefill_start_time is None:
            req.prefill_start_time = self.time

        # 这里把 prefill 粗略近似成“每 tick 吃固定 token 数”。
        req.prefill_remaining_ticks -= 1
        event["prefill"] = req.req_id

        if req.prefill_remaining_ticks > 0:
            return

        self.prefill_queue.pop(0)
        # 预填充完成时，通常马上就能产出首 token，因此这里记 first_token_time。
        req.generated_tokens = 1
        req.first_token_time = self.time
        req.token_times.append(self.time)
        self.total_output_tokens += 1
        first_tokens.append(req.req_id)

        if req.generated_tokens >= req.target_new_tokens:
            req.finish_time = self.time
            self.completed.append(req)
            completed.append(req.req_id)
        else:
            self.decode_active.append(req)

    def step(self) -> None:
        event: dict[str, object] = {
            "time": self.time,
            "arrivals": [],
            "admitted": [],
            "prefill": None,
            "first_tokens": [],
            "decode_batch": [],
            "completed": [],
        }

        self._arrive(event)
        self._admit(event)

        # Decode existing requests first. Requests that finish prefill in this
        # tick join the decode pool on the next scheduler iteration.
        self._decode_step(event)
        self._prefill_step(event)

        event["waiting"] = [req.req_id for req in self.waiting]
        event["prefill_queue"] = [req.req_id for req in self.prefill_queue]
        event["decode_active"] = [req.req_id for req in self.decode_active]
        event["kv_used"] = self.used_kv_tokens()
        event["kv_reserved"] = self.reserved_kv_tokens()
        self.timeline.append(event)
        self.time += 1

    def run(self) -> None:
        while self.pending or self.waiting or self.prefill_queue or self.decode_active:
            self.step()

    def print_timeline(self) -> None:
        print("Timeline:")
        # 这张时间线最适合配合“请求状态迁移”一起读：
        # waiting -> prefill_queue -> decode_active -> completed
        for event in self.timeline:
            print(
                f"t={event['time']:02d} "
                f"arrivals={event['arrivals']} "
                f"admitted={event['admitted']} "
                f"prefill={event['prefill']} "
                f"first_tokens={event['first_tokens']} "
                f"decode_batch={event['decode_batch']} "
                f"completed={event['completed']} "
                f"waiting={event['waiting']} "
                f"active={event['decode_active']} "
                f"kv_actual={event['kv_used']} "
                f"kv_reserved={event['kv_reserved']}/{self.max_kv_tokens}"
            )

    def print_metrics(self) -> None:
        total_time = max(self.time, 1)
        qps = len(self.completed) / total_time
        tokens_per_tick = self.total_output_tokens / total_time

        print("\nPer-request metrics:")
        for req in sorted(self.completed, key=lambda item: item.req_id):
            queue_time = req.admitted_time - req.arrival_time  # type: ignore[operator]
            # +1 是因为本模拟里“发生在当前 tick 的输出”也算进本次延迟。
            ttft = req.first_token_time - req.arrival_time + 1  # type: ignore[operator]
            total_latency = req.finish_time - req.arrival_time + 1  # type: ignore[operator]
            if len(req.token_times) > 1:
                # TPOT: 相邻输出 token 的平均间隔。
                tpot = (req.token_times[-1] - req.token_times[0]) / (
                    len(req.token_times) - 1
                )
                tpot_text = f"{tpot:.2f}"
            else:
                tpot_text = "n/a"

            print(
                f"request={req.req_id} "
                f"prompt_len={req.prompt_len} "
                f"new_tokens={req.generated_tokens} "
                f"queue_time={queue_time} "
                f"ttft={ttft} "
                f"tpot={tpot_text} "
                f"total_latency={total_latency} "
                f"token_times={req.token_times}"
            )

        print("\nGlobal metrics:")
        print(f"total_time_ticks={total_time}")
        print(f"completed_requests={len(self.completed)}")
        print(f"total_output_tokens={self.total_output_tokens}")
        print(f"qps_like_requests_per_tick={qps:.2f}")
        print(f"tokens_per_tick={tokens_per_tick:.2f}")
        print(f"max_kv_tokens={self.max_kv_tokens}")
        print(f"max_decode_batch_size={self.max_decode_batch_size}")


requests = [
    # 每个请求用 prompt 长度、目标输出长度、到达时间来刻画。
    Request(req_id="A", prompt_len=6, target_new_tokens=4, arrival_time=0),
    Request(req_id="B", prompt_len=5, target_new_tokens=5, arrival_time=0),
    Request(req_id="C", prompt_len=8, target_new_tokens=3, arrival_time=1),
    Request(req_id="D", prompt_len=4, target_new_tokens=4, arrival_time=2),
]

engine = TinyServingEngine(
    requests=requests,
    max_kv_tokens=18,
    max_decode_batch_size=2,
    prefill_tokens_per_tick=4,
)
engine.run()
engine.print_timeline()
engine.print_metrics()
