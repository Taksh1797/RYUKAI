# Mark 5.13 — AI Study Desk: Product Usability & End-to-End Completion

**Date:** 2026-12-09
**Scope:** Turn RYUKAI into a usable local AI Study Assistant (CT601-N first).
Priority: a *working application*, not retrieval-accuracy research. No benchmark chasing this milestone.

---

## 1. Existing functionality (preserved)

- Chat router (arithmetic / knowledge / study-notes / generation / unknown) unchanged.
- Note store: `~/.ryukai/notes/` — `index.json` (flat list) + per-note `<id>.json`.
  Live store verified at **4,742 entries = 65 user notes + 4,677 `ch-` doc chunks**.
- Retrieval: NoteStore TF-IDF-lite, K=5, threshold 0.1; chat carries `doc` provenance
  (`{doc_id, filename, subject_code, page_start, page_end, section, sha256}`) + ≤500-char `excerpt`.
- Document library: `~/.ryukai/docstore/` (`docs/<doc_id>.json` + `manifest.json`, **43 docs**),
  PDF located by SHA-256 over `data/import/**/*.pdf`.
- Existing endpoints (`/api/chat`, `/api/notes`, `/api/notes/{id}`, `/api/search`) intact.

## 2. User-facing features (this milestone)

- **AI Study Desk interface** (`web/index.html`, `web/app.js`, `web/style.css`): sidebar IA
  (AI Study / Documents / My Notes / About); chat shows retrieved excerpt + source + "Open source PDF".
- **Document library view**: lists the 43 CT601-N docs from the import manifest; "Open PDF" link
  only when `pdf_present` is true.
- **`GET /api/documents`** → `{documents, total, subject_code, subject_name}`.
- **`GET /pdf/{doc_id}`** → downloads the matching source PDF (SHA-256 verified), served as an
  attachment. Strictly restricted to known doc ids; traversal blocked.
- **`GET /api/notes?source=user`** and **`?source=documents`** filters; default returns everything
  (existing behavior unchanged).

## 3. Exact files modified

- `README.md` — launcher (`start-ryukai.bat`) + install/start, new "### Documents" section,
  `/api/notes` source filter note, two new API rows (`/api/documents`, `/pdf/{doc_id}`).
- `start-ryukai.bat` — double-click launcher; `python -X utf8 -m src.study_assistant` (no `-I`;
  `-I` strips cwd and breaks `import src`). Passes `%*` so `--port` works.
- `src/study_assistant.py` — `create_server(port, notes_dir, docstore_dir, docs_root)`;
  `main()` port-conflict handling; `_handle_list_notes` source filter; `/api/documents` + `/pdf/{id}` routes.
- `web/index.html`, `web/app.js`, `web/style.css` — Study Desk IA + document library + PDF links + chat provenance.
- `tests/test_mark5_13_study.py` — 8-test TDD contract (documents endpoint, PDF endpoint, notes source filter).
  *Test-side fix this session:* the two `TestNotesSourceFilter` tests created the server but never
  started it (so `urlopen` hung), and wrote notes *after* the server had already cached its in-memory
  index. Fix: start the server thread, and pre-populate the notes dir before `create_server` (matching
  the live ingest-before-boot ordering). No production code changed for this.
- Untracked working dirs from the milestone (new files): `src/chunking.py`, `src/document_ingest.py`,
  `data/import/`, `evaluations/mark5_10_semester6/`, `mark5_11_ct601/`, `mark5_12/`, and Mark 5.10–5.13 test files.

## 4. Browser verification

**Not performed.** No headless-browser visual pass was run. Per spec, browser behavior is
**not** claimed verified. The UI is confirmed to *load* (static assets return 200) and every
interaction it performs is backed by the API surface below, but pixel/layout/rendering was not
exercised in a real browser.

## 5. API + end-to-end verification (live store, port 8812)

All confirmed against the live store on 2026-12-09:

| Surface | Result |
|---|---|
| `GET /` (home page renders) | 200 |
| `GET /api/documents` | 43 docs, subject CT601-N / Artificial Intelligence, `pdf_present=True` |
| `GET /api/notes?source=user` | 65 |
| `GET /api/notes?source=documents` | 4,677 |
| `GET /api/notes` (default) | 4,742 (unchanged) |
| `GET /pdf/{doc_id}` | 200, `application/pdf`, 2,076,834 bytes, `%PDF-1.4` header |
| `GET /pdf/..%2Fsecret.pdf` / `/pdf/%2e%2e/secret.pdf` | 400 / 404 (traversal blocked) |
| `POST /api/chat` "What is artificial intelligence?" | route=`study_notes`, source=`Study Notes`, doc=`Artificial Intelligence Notes.pdf`, excerpt_len=501 |

Chat returns the *retrieved* excerpt with source attribution — not a generated/verified answer
(spec: "show actual retrieved excerpts; do not invent answers").

## 6. Test counts + full-suite result

| Suite | Result | Exit |
|---|---|---|
| `tests/test_mark5_13_study.py` | **8 passed** (10.5s) | 0 |
| `tests/test_mark5_8_study.py` (regression) | 38 passed (26.7s) | 0 |
| `tests/test_mark5_9_study.py` (regression) | 10 passed (8.4s) | 0 |
| Full `tests/` suite | **543 passed, 3 warnings** (227s) | 0 |

All run with `python -X utf8 -m pytest … --basetemp <tmp>` (no `-I`; `-I` breaks `import src`).

## 7. Existing benchmark result (unchanged, historical)

- **5.10 semester-6 eval** (`run_eval.py`): P@5=0.1672 R@5=0.7951 Hit@5=1.0 MRR=0.9742, exit 0.
- **5.7.1 QA benchmark** (`run_benchmark.py`): overall pass **99.0%**, 1 failed case
  (`ambig_006` ambiguous 2+2-or-knowledge → answered "4" via knowledge instead of abstaining).
- The 5.10 baseline artifacts (`baseline_results.json`, `baseline_report.md`) are historical and were **not** regenerated this milestone.

## 8. Startup instructions

- **Easiest:** double-click `start-ryukai.bat` in the repo root (starts the server, keeps the window
  open; `Ctrl+C` stops it). Opens `http://127.0.0.1:8765/`.
- **Terminal:** `python -m src.study_assistant` (or `python -X utf8 -m src.study_assistant`);
  add `--port <n>` if 8765 is busy.
- Import new material: `python -m src.document_ingest` (reads `data/import/`).

## 9. Known limitations

- **No browser visual verification** (Section 4) — UI behavior is asserted at the API level only.
- **Notes written after a running server boots are invisible to that server** — `NoteStore` caches
  its index in memory at startup. This matches the live flow (doc chunks are ingested on disk
  *before* the server starts), but means the running app won't see a note created out-of-band via
  the disk until a restart. No change made (existing behavior; out of scope).
- Chat answers are retrieval excerpts with source labels, not generated prose — intended.
- Live store is per-user under `~/.ryukai/`; a fresh machine has no notes/docs until material is
  imported.
- 5.7.1 `ambig_006` remains the one failing QA case (ambiguous question answered, not abstained).

## 10. Git status

```
 M README.md
 M src/study_assistant.py
 M web/app.js
 M web/index.html
 M web/style.css
?? data/import/
?? evals_sample_quality.py
?? evaluations/mark5_10_semester6/
?? evaluations/mark5_11_ct601/
?? evaluations/mark5_12/
?? src/chunking.py
?? src/document_ingest.py
?? start-ryukai.bat
?? tests/test_mark5_10_semester6.py
?? tests/test_mark5_11_chunks.py
?? tests/test_mark5_11_ingest.py
?? tests/test_mark5_11_retrieval.py
?? tests/test_mark5_11_security.py
?? tests/test_mark5_12_ingest.py
?? tests/test_mark5_13_study.py
```

- `git diff --check` → exit 0 (only CRLF line-ending notices).
- No commits, pushes, or tags (per spec).
- Test-rewritten tracked files `benchmark_results.json` and `checkpoints/final_step_1.pt` restored
  to their committed state; 4 confirmed test-generated live notes (today's "France"/"Future"
  fixtures) removed, leaving the store at the expected 65 user + 4,677 `ch-` = 4,742.
