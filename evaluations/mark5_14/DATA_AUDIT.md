# Mark 5.14 — Read-Only Data Audit (Phase A)

Date: 2026-12-09. All inspection was strictly read-only: no notes created,
deleted, or modified; no reingestion; no index rewrites; no PDF touches.

## 1. Storage locations (as resolved by the running server defaults)

| Store | Path | Present |
|---|---|---|
| Notes index + note files | `C:\Users\taksh\.ryukai\notes` | yes |
| Document store | `C:\Users\taksh\.ryukai\docstore` | yes |
| Imported PDFs (docs root) | `D:\RYUKAI\data\import` | yes |

Note: user notes and document chunks share **one** notes index. The API's
`?source=user` / `?source=documents` split is by id prefix (`ch-` = chunk).

## 2. Actual counts

| Item | Count |
|---|---|
| Note `.json` files on disk (excl. `index.json`) | **4742** |
| — document chunks (`ch-*`) | 4677 |
| — user notes | **65** |
| `index.json` entries | 4742 (= 4677 + 65) |
| Orphan index entries (no file) | 0 |
| Orphan files (not in index) | 0 |
| Malformed note files | 0 |
| Docstore records (`docs/*.json`) | 43 |
| Malformed doc records | 0 |
| `manifest.json` document keys | 43 (each `{doc_id, page_count}`) |
| Record→manifest cross-match (16-hex prefix) | 43 / 43 |
| Imported PDFs under `data/import` | 60 files, ~371 MiB |

## 3. Discrepancy vs. prior reports

Prior Mark 5.14 report text cited "66 personal notes + 2 historical test
artifacts" (implying 4677 + 66 + 2 = 4745, or a 4742 that doesn't reconcile).
The real store contains exactly **65 user notes**, all with `source: "user"`
and UUID4 ids, created 2026-12-06 (43), 2026-12-07 (20), 2026-12-08 (2).
Reconciled baseline: **4742 = 4677 chunks + 65 user notes**, zero orphans,
zero malformed. The "66 + 2" figures are outdated; no files were deleted or
forced to match any expected count. No note is identified as a test artifact
on the basis of title alone — all 65 user files are ordinary user-created
notes in the single index.

## 4. Integrity baseline (SHA-256)

Recorded in `evaluations/mark5_14/integrity_baseline.sha256`
(110 hashes: `index.json` + 65 user-note files + `manifest.json` +
43 doc records). All 110 verified read-back OK at write time. Phase I
re-checks against this file to prove the real user store was untouched by
browser testing.

## 5. Environment facts (read-only)

- Python: `python` on PATH has PyTorch; `py -3` does **not** — the launcher
  must use `python -m src.study_assistant`, not `py -3`.
- OS Application Control blocks rollup's native binary; build uses
  `frontend/scripts/rollup-wasm-hook.mjs` (ESM + CJS redirect to
  `@rollup/wasm-node`). Native rollup package left on disk.
