# tiny-distill-limit-logging-macos

A **tiny, CPU-only LoRA distillation smoke test** for diagnosing scaling limits on **GitHub-hosted macOS runners**.

This repository is intentionally conservative. It is designed to identify the **first bottleneck** (runtime, RAM, token length, checkpoint IO, eval overhead, thread behavior), not to maximize throughput.

## Why macOS limits can differ from Linux

GitHub-hosted macOS runners can behave differently from Linux runners because of:

- Different default CPU/thread behavior and scheduler characteristics
- Different memory pressure behavior and available RAM headroom
- Different filesystem/checkpoint IO performance
- Different Python/PyTorch build characteristics

Those differences can shift the first failure/slowdown point even for the same tiny smoke test.

## What this repo runs

- Fixed-label GitHub Actions job on **`macos-26`** (Apple Silicon)
- CPU-only tiny distillation run with a LoRA-wrapped student model
- Compact evaluation pass from saved checkpoint
- Verbose, timestamped logs in Actions output
- Compact JSON metrics artifacts in `outputs/metrics/`

## Expected resource envelope on standard macOS runners

This repo assumes a relatively constrained standard macOS CI envelope and keeps scope intentionally small:

- Very small synthetic dataset
- Short sequence length
- Small model dimensions
- Few optimizer steps
- Minimal checkpoint contents

Treat this as a **limit-diagnosis smoke test**, not a benchmark.

## How to read the limit logs on macOS

Look for these signals in job logs and JSON metrics:

1. **Per-step timing**  
   Every optimizer step logs elapsed runtime, step duration, and cumulative samples.
2. **Memory snapshots**  
   RSS/VMS are captured at start, model load, LoRA wrap, first fwd/bwd, each step, save, and eval boundaries.
3. **Sequence stats**  
   Input/target token min/mean/max/p95 and per-step tokens help identify token-length pressure.
4. **Training shape**  
   Per-device batch size, grad accumulation, and effective samples per optimizer step are logged.
5. **Checkpoint IO**  
   Save start/end, save duration, directory size, and file count expose IO bottlenecks.
6. **Train vs eval split**  
   Separate train, reload, eval, and generation timing isolates where wall time is spent.
7. **Data pipeline overhead**  
   Preprocessing and data loading timings detect tokenization/dataloader bottlenecks.
8. **Thread behavior**  
   Torch thread configuration is logged for quick threading sanity checks.

## Expected bottlenecks on standard macOS runners

For this tiny setup, the first bottleneck is often one of:

- CPU runtime per optimizer step
- Checkpoint IO latency
- Eval overhead (if train is very short)
- Thread under/over-subscription side-effects

At larger settings (outside this smoke-test scope), RAM and token-length effects become more likely.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/train_tiny_distill.py
python scripts/eval_tiny_distill.py --checkpoint-dir outputs/checkpoint
```

Metrics are written to `outputs/metrics/train_metrics.json` and `outputs/metrics/eval_metrics.json`.
