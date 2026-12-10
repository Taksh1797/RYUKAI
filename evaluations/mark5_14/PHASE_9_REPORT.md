# PHASE 9 — Browser Validation, Responsive Check, Visual Refinement, Data-Integrity Recheck

Mark 5.14 / RYUKAI — React + TypeScript + Vite desk served by `src/study_assistant.py`.
All browser work ran against the **isolated** test server (port **8813**, notes dir
`evaluations/mark5_14/temp_notes`). The real user store (`C:\Users\taksh\.ryukai`) was **never written to** —
see §11 for the integrity proof.

## 1. Actual data audit and reconciled counts

Read-only audit (full detail in `DATA_AUDIT.md`):

- Notes store `C:\Users\taksh\.ryukai\notes`: **4,742** note `.json` files =
  **4,677 `ch-*` document chunks + 65 user notes**. `index.json` has **4,742** entries —
  0 orphan index entries, 0 orphan files, 0 malformed note files.
- Docstore `C:\Users\taksh\.ryukai\docstore`: **43** `docs/*.json` records, 0 malformed;
  all 43 cross-match `manifest.json` (record id = `doc-` + first 16 hex of the manifest's SHA-256 key; 43/43).
- `data/import`: **60** PDFs (~371 MiB).
- **Discrepancy recorded (not forced):** the prior benchmark's claim of "66 personal notes + 2 historical
  test artifacts" is wrong. Actual count is **65 user notes** (UUID4 ids, created 2024-12-06/07/08); no file
  was classified as a test artifact by title.
- Baseline: `integrity_baseline.sha256` — 110 files (index + 65 user notes + manifest + 43 doc records).

## 2. Python interpreter and test server

- `python` (on PATH) has **torch 2.15.0+cpu**; `py -3` does **not** — so the server was started with
  `python -m src.study_assistant --port 8813 --notes-dir <temp_notes>`. (`start-ryukai.bat` still ships
  `py -3`; flagged for a later phase, not changed here.)
- Test server: **port 8813** (isolated), real store read-only via env default, notes dir overridden to the
  temp dir. No reingestion, no docstore change.

## 3. Browser and version

- **Microsoft Edge** (installed, `C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe`), driven by
  **playwright-core 1.65.2** from `frontend/node_modules` via `createRequire` — no browser download, no Vite
  source changes.

## 4. Screenshots and viewport sizes

- 4 routes (`/study /documents /notes /about`) × 4 viewports (1440×900, 1280×800, 768×1024, 390×844) =
  **16 screenshots**, `evaluations/mark5_14/screenshots/`. All 16 regenerated **after** the Phase H fix.
- Mobile viewports used `isMobile: true` (390) and touch emulation.

## 5. Actual visual inspection results

Screenshots were opened and viewed, not just created. **All 16/16 inspected** (the original 7 in the Phase 9
window plus the remaining 9 — study-1280/768, documents-1280, notes-390/768/1280, about-768/1280/1440 —
reviewed in the final-release pass on 2026-12-10). Reviewed per screen: typography, spacing, hierarchy,
alignment, sidebar behaviour, content density, button placement, document-list readability, notes layout,
mobile navigation, chat composer, overflow, clipped elements. No blank pages, broken layouts, text cut-off,
horizontal overflow, or clipped content at any viewport. No visual fix was required in the final pass.

## 6. All tested interactions and outcomes

All green on re-run (`walkthrough-phase9.mjs`, temp notes dir only):

| Interaction | Outcome |
|---|---|
| Nav to all 4 routes | loaded (SPA routes served by server static fallback) |
| Chat "What is a BPE tokenizer?" | answered (see §12 for the seeded-chunk detail) |
| Note create via "Add Note" modal → 201 `/api/notes` | listed in UI |
| Note search hit / miss | hit found, miss shows empty state |
| Open note → navigates to `/study` with the note displayed | shown |
| About page | **no PDF control present — by design** (About is static text only) |
| Note persistence after reload | persisted |

**Citation end-to-end** (source-PDF path): chat only surfaces a `.doc-ref` ("CT601-N • LPNchapter11.pdf,
p.1, Open source PDF") when the matched note carries a `doc` field, which only the ingestion pipeline writes.
To exercise it in isolation, one real chunk (`ch-06286ae0da0280a9-p01-01`) was **copied into the temp notes
dir** (real store untouched); the citation then rendered and the `/pdf/doc-06286ae0da0280a9` link returned
**200 application/pdf**.

## 7. Console errors and network failures

- Only console error: **404 on `favicon.ico`** — cosmetic; the build has no favicon. No functional impact.
- No `requestfailed` events at any viewport. API status codes: `/api/notes` 200/201, `/api/documents` 200,
  `/api/chat` 200, `/api/notes/{id}` 200. No 5xx, no failed requests.

## 8. Accessibility observations

- Every route exposes `role="dialog"` for the note modal, `aria-label`s on nav links and inputs
  (`Search notes`, `Question`), `aria-current="page"` on active nav, `role="log" aria-live="polite"` on chat.
- `:focus-visible` outline is visible on Tab at all 4 viewports (verified by computed outline).
- **Nit (not fixed):** each page has a single `h1` — fine. No a11y blockers found; not a full axe run
  (out of scope, no new deps).

## 9. Responsive layout results

- `responsive-phase9.mjs` per viewport × route, measuring `scrollWidth > innerWidth`:
  - 1440, 1280, 768 → **no overflow** on any route.
  - **390 → `/documents` overflowed (645 vs 390) — the single real defect.** All other 390 routes clean.
- Root cause: `.document-file { white-space: nowrap }` gave the document list a 613px min-content, and the
  mobile media query set `.app-shell` to `grid-template-columns: 1fr` — in CSS grid a bare `1fr` resolves to
  `minmax(min-content, 1fr)`, so the whole shell could not shrink below the longest file name.
- Fix: `grid-template-columns: minmax(0, 1fr)` in the `@media (max-width: 900px)` block (one-line change,
  `global.css`). Rebuilt; `scrollWidth` now **390**.

## 10. Visual defects found and fixed

| Defect | Fix |
|---|---|
| `/documents` horizontal overflow at 390px (645 vs 390) | `minmax(0, 1fr)` in the mobile `.app-shell` grid — one line, rebuilt, verified |
| (Phase D) static `/assets/*` bundles 404'd → blank white app | server `do_GET` static fallback added in a prior step (traversal-checked) |

Only the one responsive defect remained in Phase H; nothing else forced a rebuild.

## 11. Real data integrity comparison

Re-verified `integrity_baseline.sha256` against the real store after all browser work:
**110/110 files unchanged, 0 missing, 0 changed.** The real notes index, all 65 user notes, the manifest, and
all 43 doc records are byte-identical to the Phase A baseline. The docstore was read-only throughout
(the server has no docstore write path in this build).

## 12. Remaining limitations

- **Chat "I do not know" in isolation:** with an empty (temp) notes dir, chat returns the Unknown route —
  expected, since document chunks live in the real store, not the temp dir. Citations were proven by seeding
  one chunk copy into the temp dir (§6). A full citation sweep across all 43 docs was **not** run.
- **`browser:check` script:** `frontend/package.json` points `browser:check` at a nonexistent
  `scripts/browser-check.mjs`; `frontend/scripts/` contains only `rollup-wasm-hook.mjs`. Left as-is (no
  unrelated refactoring).
- **About page copy:** says "Start with `start-ryukai.bat` (or `python src/study_assistant.py`)". The bare
  `python src/study_assistant.py` form does not work — it must run as a module
  (`python -m src.study_assistant`). Not fixed here (doc-only, out of scope).
- **`start-ryukai.bat`** still invokes `py -3` (no torch) — deferred to a later phase per spec.
- **`temp_notes`** retains one seeded real chunk + one walkthrough note — both inside the isolated test dir,
  not the user store.
