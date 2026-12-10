# RYUKAI — Research & Experimentation Platform

A minimal PyTorch-based GPT training and experimentation framework. Supports configuration-driven experiments, deterministic benchmarks, run comparison, and lightweight version management — all on CPU.

Also includes the **Mark 5.8/5.9 Study Assistant**: a local, offline-first study app (web UI + JSON note store + deterministic retrieval) built on the Mark 5.7 hybrid QA router.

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

## Study Assistant (Mark 5.8 / 5.9)

A local, **offline-first** study assistant: a vanilla-JS web UI over a stdlib-only HTTP server that answers questions via the Mark 5.7 hybrid QA router (Arithmetic → Unknown → Knowledge Base → Study Notes → honest "I do not know") and serves a JSON-file note store with deterministic retrieval. No cloud, no external APIs, no new dependencies.

### Prerequisites
- **Python 3.10+** (stdlib `http.server`, `pathlib`, `uuid` — no third-party packages for the app itself).
- **PyTorch** is required only because the router lazily imports `src/router`, which loads the Mark 5.7 knowledge base and (optionally) the model. Install per your environment; the app runs entirely on CPU.
- A web browser.

### Install / Start (Windows)
No build step, no packaging. Easiest start — double-click `start-ryukai.bat` in the repo root (it starts the server and keeps the window open; `Ctrl+C` stops it). Or from a terminal:

```powershell
# activate your venv / interpreter that has torch, then:
python -m src.study_assistant
```

Then open **http://127.0.0.1:8765/** in a browser. Options:

```powershell
python -m src.study_assistant --port 8765 --notes-dir D:\my-notes
```

- `--port` defaults to `8765`.
- `--notes-dir` overrides where notes live (see below).

To stop, `Ctrl+C` in the terminal.

### Notes storage / persistence
- Notes are plain JSON, one file per note, plus an `index.json`, written atomically (temp + rename).
- Default location: `~/.ryukai/notes/` (on Windows: `C:\Users\<you>\.ryukai\notes\`).
- Override with `--notes-dir` or the environment variable `RYUKAI_NOTES_DIR`.
- Data persists across restarts; delete the directory to reset.

### Documents
- The web UI's Documents view lists documents from the import manifest at `~/.ryukai/docstore/` (override: `RYUKAI_DOCSTORE_DIR`).
- Source PDFs are read-only under `data/import/`; the `/pdf/{doc_id}` endpoint only serves PDFs whose SHA-256 matches a known imported document, and downloads it as an attachment.
- Import new material with `python -m src.document_ingest` (see `data/import/`).

### API endpoints
| Method | Path | Purpose |
|--------|------|---------|
| GET | `/` | web UI (`index.html`) |
| GET | `/web/*` | static assets (`app.js`, `style.css`), path-traversal guarded |
| GET | `/api/notes` | list notes → `{notes, total}` (`?source=user` or `?source=documents` filters the source) |
| GET | `/api/notes/search?q=…` | TF-IDF-lite keyword search → `{results, query, total}` |
| GET | `/api/notes/{id}` | exact note by UUID → `200` note / `404` |
| POST | `/api/notes` | create note (title, content, tags) → `201` |
| POST | `/api/chat` | `{question}` → `{route, answer, source, note_id}`; rate-limited |
| GET | `/api/documents` | list imported documents → `{documents, total, subject_code, subject_name}` |
| GET | `/pdf/{doc_id}` | download the matching source PDF (SHA-256 verified) → `200` attachment / `404` |

### Security boundaries
- Binds to **`127.0.0.1` only** (hardcoded) — not reachable from the network.
- Static file serving is guarded against path traversal; MIME is whitelisted.
- Request bodies are capped at 10 KB; per-field length caps on inputs; chat endpoint is rate-limited (30 req / 60 s).
- Note content is served raw by the API and escaped in the browser before render; do not trust third-party content pasted into notes.

### Known limitations
- Retrieval is keyword TF-IDF-lite: no stemming, no embeddings, no semantic match. Synonyms ("loop" vs "loops") and 1-char queries may not match; stopword-only / short queries fall back to substring matching.
- The underlying GPT is intentionally not used for open answers (it does not generalize); open questions not covered by notes or the KB get a straight "I do not know."
- 858K-param, CPU-only, educational scale — not for production.

### Troubleshooting
- **Port in use:** change `--port` (or set another).
- **"Web root not found" on start:** you must run from the repo root so `web/` is located relative to `src/`.
- **Notes not appearing:** confirm `--notes-dir` / `RYUKAI_NOTES_DIR` points where you expect; each note is a `<uuid>.json` file.
- **Answers "I do not know":** expected for out-of-scope questions; add a note or a KB entry to cover it.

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
# Full suite (508 tests)
python -m pytest tests/ -v

# Quick check
python -m pytest tests/ --tb=no -q
```

Test breakdown (508 tests): pipeline/regression/research modules, QA dataset & training harnesses (Mark 5.3–5.6), router (Mark 5.7, 28), Study Assistant (Mark 5.8: 38, Mark 5.9: 10), and research-module regression suites.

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

*RYUKAI Mark 5.9 — 508 tests passing. See VERIFICATION_REPORT.md for full correctness details.*
