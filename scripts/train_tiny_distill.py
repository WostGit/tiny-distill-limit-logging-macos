import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from logging_utils import (
    StepLogger,
    bottleneck_summary,
    dir_size_bytes,
    ensure_dir,
    get_memory_snapshot,
    get_platform_info,
    length_stats,
    now_s,
    utc_ts,
    write_json,
)


class TinyTextDataset(Dataset):
    def __init__(self, inputs: torch.Tensor, targets: torch.Tensor):
        self.inputs = inputs
        self.targets = targets

    def __len__(self):
        return self.inputs.size(0)

    def __getitem__(self, idx):
        return {"input_ids": self.inputs[idx], "target_ids": self.targets[idx]}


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


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scaling = alpha / rank
        in_f = base.in_features
        out_f = base.out_features
        self.A = nn.Parameter(torch.zeros(in_f, rank))
        self.B = nn.Parameter(torch.zeros(rank, out_f))
        nn.init.kaiming_uniform_(self.A, a=5**0.5)
        nn.init.zeros_(self.B)
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.A @ self.B) * self.scaling


@dataclass
class Config:
    seed: int = 42
    runner_label: str = "macos-26"
    output_dir: str = "outputs"
    metrics_dir: str = "outputs/metrics"
    checkpoint_dir: str = "outputs/checkpoint"
    num_samples: int = 64
    seq_len: int = 32
    vocab_size: int = 128
    hidden_dim: int = 64
    micro_batch_size: int = 4
    grad_accum_steps: int = 2
    max_optimizer_steps: int = 8
    learning_rate: float = 5e-3


def build_synthetic_tokenized_data(cfg: Config):
    torch.manual_seed(cfg.seed)
    start = now_s()
    inputs = torch.randint(3, cfg.vocab_size, (cfg.num_samples, cfg.seq_len), dtype=torch.long)
    targets = torch.roll(inputs, shifts=-1, dims=1)
    preprocess_s = now_s() - start
    return inputs, targets, preprocess_s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner-label", default=os.environ.get("RUNNER_LABEL", "macos-26"))
    args = parser.parse_args()

    cfg = Config(runner_label=args.runner_label)
    ensure_dir(cfg.output_dir)
    ensure_dir(cfg.metrics_dir)
    ensure_dir(cfg.checkpoint_dir)

    run_start = now_s()
    memory = [get_memory_snapshot("process_start")]
    platform_info = get_platform_info(cfg.runner_label)
    print(f"[{utc_ts()}] [platform] {platform_info}", flush=True)

    inputs, targets, preprocessing_s = build_synthetic_tokenized_data(cfg)
    input_lengths = [cfg.seq_len for _ in range(cfg.num_samples)]
    target_lengths = [cfg.seq_len for _ in range(cfg.num_samples)]

    ds = TinyTextDataset(inputs, targets)

    dl_start = now_s()
    loader = DataLoader(ds, batch_size=cfg.micro_batch_size, shuffle=False, num_workers=0)
    loader_list = list(loader)
    data_load_s = now_s() - dl_start
    print(f"[{utc_ts()}] [data] preprocessing_s={preprocessing_s:.6f} data_load_s={data_load_s:.6f}", flush=True)

    teacher = TinyLM(cfg.vocab_size, cfg.hidden_dim)
    student = TinyLM(cfg.vocab_size, cfg.hidden_dim)
    memory.append(get_memory_snapshot("after_model_load"))

    student.proj = LoRALinear(student.proj, rank=4, alpha=8.0)
    memory.append(get_memory_snapshot("after_lora_wrapping"))

    opt_params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(opt_params, lr=cfg.learning_rate)

    step_logger = StepLogger(run_start_s=run_start)
    tokens_per_step = []
    first_fwb_logged = False

    optimizer_step = 0
    train_start = now_s()
    optimizer.zero_grad(set_to_none=True)

    for i, batch in enumerate(loader_list):
        input_ids = batch["input_ids"]
        target_ids = batch["target_ids"]

        with torch.no_grad():
            teacher_logits = teacher(input_ids)

        student_logits = student(input_ids)
        kd_loss = F.kl_div(
            F.log_softmax(student_logits, dim=-1),
            F.softmax(teacher_logits, dim=-1),
            reduction="batchmean",
        )
        ce_loss = F.cross_entropy(student_logits.reshape(-1, cfg.vocab_size), target_ids.reshape(-1))
        loss = (0.7 * kd_loss + 0.3 * ce_loss) / cfg.grad_accum_steps
        loss.backward()

        if not first_fwb_logged:
            memory.append(get_memory_snapshot("after_first_forward_backward"))
            first_fwb_logged = True

        if (i + 1) % cfg.grad_accum_steps == 0:
            step_start = now_s()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_step += 1
            samples_in_step = cfg.micro_batch_size * cfg.grad_accum_steps
            tokens = int(input_ids.numel() * cfg.grad_accum_steps)
            tokens_per_step.append(tokens)
            step_logger.log_step(
                optimizer_step=optimizer_step,
                step_start_s=step_start,
                samples_in_step=samples_in_step,
                tokens_in_step=tokens,
            )
            memory.append(get_memory_snapshot(f"optimizer_step_{optimizer_step}"))

            if optimizer_step >= cfg.max_optimizer_steps:
                break

    train_duration_s = now_s() - train_start

    memory.append(get_memory_snapshot("before_save"))
    save_start_s = now_s()
    save_start_ts = utc_ts()
    ckpt_path = Path(cfg.checkpoint_dir) / "student.pt"
    torch.save(
        {
            "state_dict": student.state_dict(),
            "config": {
                "vocab_size": cfg.vocab_size,
                "hidden_dim": cfg.hidden_dim,
            },
        },
        ckpt_path,
    )
    save_end_ts = utc_ts()
    save_duration_s = now_s() - save_start_s
    ckpt_size_bytes, ckpt_files = dir_size_bytes(cfg.checkpoint_dir)
    memory.append(get_memory_snapshot("after_save"))

    memory.append(get_memory_snapshot("before_eval"))

    metrics = {
        "platform": platform_info,
        "training_shape": {
            "per_device_batch_size": cfg.micro_batch_size,
            "gradient_accumulation_steps": cfg.grad_accum_steps,
            "effective_samples_per_optimizer_step": cfg.micro_batch_size * cfg.grad_accum_steps,
            "max_optimizer_steps": cfg.max_optimizer_steps,
        },
        "sequence_stats": {
            "input": length_stats(input_lengths),
            "target": length_stats(target_lengths),
            "tokens_per_optimizer_step": tokens_per_step,
        },
        "timings": {
            "preprocessing_s": round(preprocessing_s, 6),
            "data_load_s": round(data_load_s, 6),
            "train_duration_s": round(train_duration_s, 6),
            "run_elapsed_s": round(now_s() - run_start, 6),
        },
        "checkpoint": {
            "save_start_utc": save_start_ts,
            "save_end_utc": save_end_ts,
            "save_duration_s": round(save_duration_s, 6),
            "checkpoint_size_bytes": ckpt_size_bytes,
            "checkpoint_size_mb": round(ckpt_size_bytes / (1024 * 1024), 6),
            "file_count": ckpt_files,
            "path": str(ckpt_path),
        },
        "step_events": step_logger.events,
        "memory_snapshots": memory,
    }

    write_json(Path(cfg.metrics_dir) / "train_metrics.json", metrics)
    print(f"[{utc_ts()}] [done] wrote outputs/metrics/train_metrics.json", flush=True)


if __name__ == "__main__":
    main()
