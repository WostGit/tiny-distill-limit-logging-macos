# AGENTS Instructions

- Preserve and extend the limit-focused instrumentation for timing, memory, token statistics, checkpoint IO, eval timing, and thread logging.
- Do not remove verbose timing/memory logs unless they are replaced by better, equally actionable instrumentation.
- Keep changes small and reproducible.
- Favor conservative smoke-test settings over ambitious scaling changes.
- Keep workflow runner labels fixed for reproducibility (avoid floating labels when a fixed label exists).
