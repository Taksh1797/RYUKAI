# RYUKAI — Research & Experimentation Platform

A minimal PyTorch-based GPT training and experimentation framework. Supports configuration-driven experiments, deterministic benchmarks, run comparison, and lightweight version management — all on CPU.

---

## Quick Start

```bash
# Initialize a baseline config
python -m src.research.cli init --name my-exp --train-data data/train.txt --output configs/my-exp.json

# Validate the config
python -m src.research.cli validate-config configs/my-exp.json

# Compute deterministic config hash
python -m src.research.cli config-hash configs/my-exp.json

# Run the experiment
python -m src.research.cli run configs/my-exp.json

# Inspect results
python -m src.research.cli list
python -m src.research.cli show <run-id>
python -m src.research.cli evaluate <run-id>
```

---

## Project Structure

```
D:\RYUKAI
├── src/
│   ├── model.py           # GPT (4-lay, 4-hd, 128-emb, vocab 256)
│   ├── train.py           # Trainer + AdamW
│   ├── dataset.py         # Byte-level dataloader
│   ├── tokenizer.py       # Deterministic byte-level tokenizer
│   └── research/          # Mark 2 research module
│       ├── cli.py         # ryukai CLI
│       ├── config.py      # ExperimentConfig dataclasses
│       ├── runner.py      # ExperimentRunner
│       ├── registry.py    # Filesystem experiment registry
│       ├── comparator.py  # Run comparison logic
│       ├── evaluator.py   # Metrics + convergence detection
│       └── version_manager.py  # Promote → versions
├── benchmarks/
│   └── run_benchmarks.py  # Multi-thread microbenchmarks
├── tests/
│   ├── test_pipeline.py   # 11 unit tests (tokenizer→trainer)
│   ├── test_regression.py # 36 boundary-condition tests
│   ├── test_research.py   # 55 research-module tests
│   └── test_cli_regression.py  # 3 CLI regression tests
├── data/                  # train.txt / val.txt (provided)
├── configs/               # Generated experiment JSON configs
├── experiments/
│   ├── runs/              # Experiment run outputs
│   └── versions/          # Promoted version checkpoints
├── checkpoints/           # Saved model checkpoints (.pt)
├── benchmark_results.json # Thread-count benchmark data
└── VERIFICATION_REPORT.md # Full correctness documentation
```

---

## Running Tests

```bash
# Full suite (105 tests)
python -m pytest tests/ -v

# Quick check
python -m pytest tests/ --tb=no -q
```

Test breakdown: 11 pipeline + 36 regression + 55 research + 3 CLI = **105 tests**.

---

## Running Benchmarks

```bash
python benchmarks/run_benchmarks.py
```

Produces `benchmark_results.json` with threaded throughput data (4/6/8 threads). All thread counts converge to identical final loss (deterministic with seed=42).

---

## CLI Reference

| Command | Description |
|---------|-------------|
| `init` | Create experiment config from template |
| `run <config>` | Execute full training run |
| `list` | List runs in registry |
| `show <id>` | Show detailed run info |
| `evaluate <id>` | Recompute metrics from run artifacts |
| `compare <base> <cand…>` | Compare runs (table or detail format) |
| `promote <id>` | Promote completed run to a version |
| `versions` | List promoted versions and aliases |
| `config-hash <f>` | Print deterministic config hash |
| `validate-config <f>` | Validate config schema + file existence |

Global flags: `--runs-dir` (default `experiments/runs`), `--versions-dir` (default `experiments/versions`).

---

## Model Specs

| Parameter | Value |
|-----------|-------|
| Architecture | GPT (causal transformer) |
| Layers | 4 |
| Heads | 4 |
| Embed dim | 128 |
| Vocab size | 256 (byte-level, enforced) |
| Context length | 256 |
| Parameters | ~858,880 |
| Optimizer | AdamW (`betas=(0.9, 0.95)`, `weight_decay=0.1`) |
| Device | CPU only |
| Precision | FP32 |
| Gradient clip | 1.0 |

---

## Hard Constraints (Do Not Modify)

- **vocab_size must be 256** — rejecting any other value is intentional and tested
- **No RSI** — do not implement RSI indicator
- **No Rust** — pure Python/PyTorch
- **No dashboard** — CLI and JSON only
- **No external LLM APIs** — all inference is local
- **No gradient accumulation** — values != 1 raise `ValueError` immediately
- **No auto-promote** — manual promotion only; `auto_promote_best()` was removed intentionally
- **CPU-only training** — no CUDA/GPU paths added

---

## Limitations

1. **Small scale**: 858K params, designed for educational/validation use, not production.
2. **CPU only**: No GPU acceleration; scaling to larger models requires hardware changes.
3. **Fixed vocab_size=256**: Legacy checkpoints with other vocab sizes are rejected at load.
4. **No distributed training**: Single-process, single-machine only.
5. **JSON-only persistence**: No Weights & Biases, MLflow, or similar integrations.
6. **Deterministic but slow**: Fixed-seed training is reproducible but not optimized for speed.

---

## Known Issues

- Thread-count benchmarks show best throughput at 4 threads on the reference hardware; higher counts (6, 8) increase wall-clock time due to OS scheduling overhead, despite identical loss convergence.
- `benchmark_results.json` timestamps update naturally on each benchmark run; the consistency test validates structure and numeric relationships but does not pin absolute wall-clock values.

---

*RYUKAI Mark 2 — 105 tests passing. See VERIFICATION_REPORT.md for full correctness details.*
