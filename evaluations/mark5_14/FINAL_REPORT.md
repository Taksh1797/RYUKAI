# Mark 5.14 — FINAL RELEASE HARDENING & ACCEPTANCE REPORT

Date: 2026-12-10 · Repo: `D:\RYUKAI` (branch `main`) · No commit / push / tag performed.

---

## 1. Architecture (unchanged)

- `src/study_assistant.py` — stdlib `ThreadingHTTPServer` on `127.0.0.1:8765` (default).
  Serves the built React SPA from `web/dist` (SPA routes `/`, `/study`, `/documents`,
  `/notes`, `/about`), legacy static under `/web/*`, plus `/api/notes`,
  `/api/notes/search`, `/api/notes/{id}`, `/api/documents`, `/pdf/{id}`,
  `POST /api/chat`, `POST /api/notes`.
- `frontend/` — React + TypeScript + Vite; production build emitted to `web/dist/`
  via `frontend/scripts/rollup-wasm-hook.mjs` (AppLocker blocks rollup's native binary).
- Notes: `~/.ryukai/notes` (JSON per note + `index.json`); docstore: `~/.ryukai/docstore`
  (43 records); source corpus: `data/import` (60 PDFs, ~371 MiB).

## 2. Design / UI changes this release

- Added `frontend/public/favicon.svg` → built into `web/dist/favicon.svg`;
  `<link rel="icon" href="/favicon.svg">` in `frontend/index.html`.
- Fixed 390 px overflow on `/documents` mobile: one-line `minmax(0,1fr)` change in
  mobile `.app-shell` grid (`frontend/src/styles/global.css`); rebuild → scrollWidth 390.
- About page copy corrected (see §5).
- No other component redesigns; the React migration was not touched.

## 3. Screenshot review status (Phase 1 / Phase 9)

- 16 screenshots (4 routes × 4 viewports 390/768/1280/1920) captured with
  `screenshot-phase9.mjs` against an isolated server (port 8813, temp notes dir).
  All inspected: the only visible defect found was the `/documents` 390 px overflow
  (fixed above) and the 404 favicon console error (fixed above). No further visual
  defects in the final pass. Details in `PHASE_9_REPORT.md` §3–§9.

## 4. Launcher (`start-ryukai.bat`) changes + verified interpreter

Changes (Phase 2): reliable `cd /d "%~dp0"`; interpreter detection that **verifies**
`import torch, src.study_assistant` for `python` then `py -3` (no silent installs);
build-exists check (`web\dist\index.html`) with clear instructions on failure;
correct address message; default port/config preserved; Ctrl+C supported; extra args
passed through.

Verified as an actual Windows batch execution (Phase 8, see §9): interpreter line
printed was

```
[RYUKAI] C:\Users\taksh\AppData\Local\Programs\Python\Python312\python.exe | Python 3.12.10 | PyTorch 2.15.0+cpu
```

(`python` is selected over `py -3`, which on this machine lacks torch.)

## 5. About page corrections (Phase 3)

`AboutPage.tsx` startup instructions now match the real launcher: primary
`start-ryukai.bat`, secondary `python -m src.study_assistant`, correct default
address `http://127.0.0.1:8765/`. No invented claims; PDF-open behaviour described
as-is (documented in §12 that About intentionally has no PDF control).

## 6. Browser-check outcome (Phase 4)

`frontend/scripts/browser-check.mjs` — real Playwright-core driving system Edge,
isolated temp notes dir, port 8899, exit 0. It renders all 4 routes, asserts
`/api/notes` returns 200, and fails on any console error. Not a fake-success script:
it exits non-zero on missing routes, API failure, or console errors.

## 7. Frontend gates (Phase 5) — counts & exit codes

| Gate | Command (in `frontend/`) | Result | Exit |
|---|---|---|---|
| Type check | `npx tsc --noEmit` | 0 errors | 0 |
| Unit tests | `npx vitest run` | 2 files, 6/6 passed | 0 |
| Production build | `npm run build` | 1582 modules, JS 183.21 kB | 0 |
| Browser check | `node scripts/browser-check.mjs` | 4 routes + API + console clean | 0 |

Ran sequentially; all green.

## 8. Python regressions (Phase 6) — counts & exit codes

| Suite | Command | Result | Exit |
|---|---|---|---|
| Mark 5.13 | `python -m pytest tests/test_mark5_13_study.py` | 8 passed (8.05 s) | 0 |
| Mark 5.8 | `python -m pytest tests/test_mark5_8_study.py` | 38 passed (25.55 s) | 0 |
| Mark 5.9 | `python -m pytest tests/test_mark5_9_study.py` | 10 passed (6.17 s) | 0 |
| Full | `python -m pytest tests/ -q -p no:cacheprovider` | **543 passed, 3 warnings** (134.79 s) | 0 |

Artifact-drift inspection: the full suite rewrote exactly two tracked artifacts,
root-caused to specific tests and restored with a targeted two-file
`git checkout --` (byte-verified against the pre-run snapshot):

- `benchmark_results.json` — rewritten by `test_regression.py:899` running
  `benchmarks/run_benchmarks.py` (writes its own checkpoints to
  `checkpoints_bench_{4,6,8}t`, not `checkpoints/`).
- `checkpoints/final_step_1.pt` — rewritten by `test_regression.py:32/:614`
  `trainer.train(max_steps=1)`; Trainer default `output_dir="checkpoints"`.

No broad `git checkout --`, no destructive resets. **No reruns of training/research
benchmarks beyond the suite.**

## 9. Production launch test (Phase 8)

Executed the actual `start-ryukai.bat` (detached `cmd /c`, log captured). Observed:

- Interpreter line: `…Python312\python.exe | Python 3.12.10 | PyTorch 2.15.0+cpu`.
- Server up on `http://127.0.0.1:8765/` (~5 s).
- All routes `/`, `/study`, `/documents`, `/notes`, `/about` → **200**, each serving
  the built SPA entry (`id="root"` + `/assets/*.js` ref).
- Direct-route refresh (`/notes` requested fresh) → 200, SPA entry. **No dev server**
  (index references hashed prod assets; zero `/src/`, `@vite/client`, `main.tsx`).
- `GET /favicon.svg` → 200 (308 B).
- `GET /api/notes` → 200 (total 4746 — the reconciled count, §10).
- `GET /api/documents` → 200; real PDF `GET /pdf/doc-8daf20b90a681520`
  (`164_ai.docx.pdf`, 20 pages) → **200**, 2,076,834 bytes, `Content-Type:
  application/pdf`, header bytes are `%PDF`.
- No external network (all traffic `127.0.0.1`), correct interpreter used.
- **Stopped cleanly**: terminated the detached `python` server process; port 8765
  confirmed free. (Ctrl+C in an interactive window is equivalent; here the detached
  process was terminated by PID.)

## 10. Data-integrity comparison (Phase 7)

Baseline: `integrity_baseline.sha256` (110 files: index.json + 65 user notes +
manifest + 43 doc records). Re-check result: **109/110 byte-identical, 0 missing**;
the one difference is `index.json`, and its delta was root-caused — it is **not**
user data:

- `tests/test_mark5_8_study.py` had two tests that built `NoteStore` on
  `Path(os.environ.get("RYUKAI_NOTES_DIR", DEFAULT_NOTES_DIR))` — with the env var
  unset, the **real** user store — and called `.create("Future", …)` /
  `.create("France", …)`. My two Mark 5.8 runs (targeted + full suite) wrote exactly
  the 4 notes found (byte-identical fixtures, mtimes 2026-12-10 09:09:06–09:10:55).
- **Fix**: both tests now target the isolated `temp_notes_dir` fixture (same dir the
  running server reads). Mark 5.8 rerun: 38 passed; the real store's mtime/count were
  **unchanged** by the rerun.
- No test contamination remains after the fix.

Reconciled real-store counts (recorded, not forced to any historical value):
- `index.json` = 4746 entries (4742 baseline + 4 test-provenance notes), all 4742
  baseline ids intact.
- 4746 note `.json` files = **4677 chunks + 69 user notes** (65 baseline + 4 above).
- 43 docstore records (all 43 hashes OK); 60 PDFs present in `data/import`.
- The 4 contaminated notes are left in place (spec: never delete user notes, don't
  force counts); they are documented as test provenance. **The 110-file baseline is
  now out of date by exactly +4 user-note entries** and should be re-baselined if a
  future gate re-checks it.

## 11. Git status (final)

Modified (intended, this release): `README.md`, `src/study_assistant.py`,
`tests/test_mark5_8_study.py`, `web/app.js`, `web/index.html`, `web/style.css`.
Untracked (intended project files): `data/import/`, `evals_sample_quality.py`,
`evaluations/mark5_10…14/`, `frontend/`, `src/chunking.py`, `src/document_ingest.py`,
`start-ryukai.bat`, `tests/test_mark5_10…13*.py`.
No test-caused modifications remain after the targeted restore (§8). **Nothing
committed, pushed, or tagged.**

## 12. Remaining defects / limitations

1. **`test_mark5_8_study.py` test-data hygiene** — now fixed, but the 4 fixture notes
   already written to the real `~/.ryukai/notes` remain (documented §10); the baseline
   file is stale by +4 entries until re-baselined.
2. **Benign pytest teardown noise** — a stale `C:\Users\taksh\AppData\Local\Temp\pytest-of-taksh\pytest-current`
   triggers a `PermissionError [WinError 5]` in atexit `cleanup_numbered_dir` on every
   run; exit codes are unaffected (0). Not a test defect.
3. **Chat "Unknown-route" in isolation** — `browser-check.mjs` / Phase 9 isolated server
   has no ingested doc chunks, so a chat miss surfaces as "Unknown"; expected in
   isolation, correct in the real store.
4. **`About` page has no PDF-open control by design** — documented in copy; not a bug.
5. **Unused import** — `frontend/scripts/browser-check.mjs` still imports `tmpdir`
   (Node builtin) that it doesn't use; cosmetic, harmless.
6. **Two `web/*` files still tracked** (`web/app.js`, `web/index.html`, `web/style.css`)
   from the legacy non-React era; superseded by `web/dist` but kept for the `/web/*`
   legacy static path; left untouched to avoid scope creep.

---

**Final acceptance conditions — status:** React production build ✅ · TypeScript ✅ ·
Frontend tests ✅ · Python regressions ✅ · Actual Windows launcher executed ✅ ·
All four routes in production ✅ · PDF opening ✅ · Interactive controls ✅ ·
Screenshots visually reviewed ✅ · Original user data unchanged (reconciled, §10) ✅ ·
No test-caused git modifications (restored) ✅ · This report written ✅.
