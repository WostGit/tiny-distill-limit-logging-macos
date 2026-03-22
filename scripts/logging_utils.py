import json
import math
import os
import platform
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch


def utc_ts() -> str:
    return datetime.now(timezone.utc).isoformat()


def now_s() -> float:
    return time.perf_counter()


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def bytes_to_mb(x: int) -> float:
    return round(x / (1024 * 1024), 3)


def percentile(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.array(values, dtype=np.float64), q))


def length_stats(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"min": 0, "mean": 0.0, "max": 0, "p95": 0.0}
    return {
        "min": int(min(values)),
        "mean": round(float(statistics.fmean(values)), 4),
        "max": int(max(values)),
        "p95": round(percentile(values, 95), 4),
    }


def get_memory_snapshot(tag: str) -> dict[str, Any]:
    p = psutil.Process(os.getpid())
    mem = p.memory_info()
    snapshot = {
        "tag": tag,
        "timestamp_utc": utc_ts(),
        "rss_mb": bytes_to_mb(mem.rss),
        "vms_mb": bytes_to_mb(mem.vms),
    }
    print(
        f"[{snapshot['timestamp_utc']}] [mem] tag={tag} rss_mb={snapshot['rss_mb']} vms_mb={snapshot['vms_mb']}",
        flush=True,
    )
    return snapshot


def get_platform_info(runner_label: str) -> dict[str, Any]:
    return {
        "runner_label": runner_label,
        "os": platform.system(),
        "os_version": platform.platform(),
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_threads": {
            "num_threads": torch.get_num_threads(),
            "num_interop_threads": torch.get_num_interop_threads(),
        },
    }


def dir_size_bytes(path: str | Path) -> tuple[int, int]:
    total = 0
    files = 0
    p = Path(path)
    if not p.exists():
        return 0, 0
    for child in p.rglob("*"):
        if child.is_file():
            files += 1
            total += child.stat().st_size
    return total, files


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


@dataclass
class StepLogger:
    run_start_s: float
    cumulative_samples: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)

    def log_step(
        self,
        optimizer_step: int,
        step_start_s: float,
        samples_in_step: int,
        tokens_in_step: int,
    ) -> dict[str, Any]:
        step_end = now_s()
        self.cumulative_samples += samples_in_step
        event = {
            "timestamp_utc": utc_ts(),
            "optimizer_step": optimizer_step,
            "elapsed_since_start_s": round(step_end - self.run_start_s, 6),
            "step_duration_s": round(step_end - step_start_s, 6),
            "cumulative_samples": self.cumulative_samples,
            "samples_in_step": samples_in_step,
            "tokens_in_step": tokens_in_step,
        }
        self.events.append(event)
        print(
            "[{timestamp_utc}] [step] optimizer_step={optimizer_step} "
            "elapsed_since_start_s={elapsed_since_start_s} step_duration_s={step_duration_s} "
            "samples_cumulative={cumulative_samples} tokens_in_step={tokens_in_step}".format(**event),
            flush=True,
        )
        return event


def bottleneck_summary(train_metrics: dict[str, Any], eval_metrics: dict[str, Any]) -> dict[str, Any]:
    steps = train_metrics.get("step_events", [])
    mean_step = statistics.fmean([s["step_duration_s"] for s in steps]) if steps else 0.0
    save = train_metrics.get("checkpoint", {}).get("save_duration_s", 0.0)
    preprocess = train_metrics.get("timings", {}).get("preprocessing_s", 0.0)
    dataload = train_metrics.get("timings", {}).get("data_load_s", 0.0)
    eval_duration = eval_metrics.get("timings", {}).get("eval_duration_s", 0.0)
    reload_duration = eval_metrics.get("timings", {}).get("reload_duration_s", 0.0)

    candidates = {
        "runtime_per_step": mean_step,
        "checkpoint_io": save,
        "data_preprocessing": preprocess + dataload,
        "eval_overhead": eval_duration + reload_duration,
    }
    top = max(candidates, key=candidates.get) if candidates else "unknown"
    return {
        "candidate_scores_seconds": {k: round(v, 6) for k, v in candidates.items()},
        "first_limit_candidate": top,
    }
