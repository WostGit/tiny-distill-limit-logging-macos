import argparse
from pathlib import Path

import torch
import torch.nn as nn

from logging_utils import (
    bottleneck_summary,
    get_memory_snapshot,
    now_s,
    utc_ts,
    write_json,
)


class TinyLM(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(input_ids)
        x = torch.tanh(self.proj(x))
        return self.out(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default="outputs/checkpoint")
    parser.add_argument("--metrics-dir", default="outputs/metrics")
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=32)
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint_dir) / "student.pt"
    memory = [get_memory_snapshot("eval_start")]

    reload_start = now_s()
    payload = torch.load(ckpt_path, map_location="cpu")
    cfg = payload["config"]
    model = TinyLM(cfg["vocab_size"], cfg["hidden_dim"])
    model.load_state_dict(payload["state_dict"], strict=False)
    model.eval()
    reload_duration_s = now_s() - reload_start
    print(f"[{utc_ts()}] [eval] reload_duration_s={reload_duration_s:.6f}", flush=True)

    memory.append(get_memory_snapshot("after_reload"))

    eval_input = torch.randint(3, cfg["vocab_size"], (args.eval_batch_size, args.seq_len), dtype=torch.long)

    eval_start = now_s()
    with torch.no_grad():
        logits = model(eval_input)
        loss = logits.float().mean().item()
    eval_duration_s = now_s() - eval_start

    gen_start = now_s()
    with torch.no_grad():
        next_token = logits[:, -1, :].argmax(dim=-1)
    generation_duration_s = now_s() - gen_start

    memory.append(get_memory_snapshot("after_eval"))

    eval_metrics = {
        "timings": {
            "reload_duration_s": round(reload_duration_s, 6),
            "eval_duration_s": round(eval_duration_s, 6),
            "generation_duration_s": round(generation_duration_s, 6),
        },
        "eval": {
            "mean_logit_value": round(loss, 6),
            "generated_token_ids": next_token.tolist(),
        },
        "memory_snapshots": memory,
    }

    metrics_dir = Path(args.metrics_dir)
    write_json(metrics_dir / "eval_metrics.json", eval_metrics)

    train_metrics = {}
    train_path = metrics_dir / "train_metrics.json"
    if train_path.exists():
        import json

        train_metrics = json.loads(train_path.read_text(encoding="utf-8"))
        summary = bottleneck_summary(train_metrics, eval_metrics)
        write_json(metrics_dir / "bottleneck_summary.json", summary)
        print(f"[{utc_ts()}] [summary] {summary}", flush=True)

    print(f"[{utc_ts()}] [done] wrote outputs/metrics/eval_metrics.json", flush=True)


if __name__ == "__main__":
    main()
