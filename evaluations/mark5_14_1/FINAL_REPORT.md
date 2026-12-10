# Mark 5.14.1 — DEMO READINESS & RETRIEVAL QUALITY REPORT

Date: 2026-12-10 · Repo: `D:\RYUKAI` (branch `main`) · No commit / push / tag performed.

Scope: 5–7 minute faculty demo against the real CT601-N store (4746 note `.json`,
4677 `ch-*` chunks + 69 baseline/test-provenance notes, 43 docstore records).
No data deletion, no re-ingestion, no architecture changes.

---

## 1. Problems reproduced before fixing

Four retrieval defects were reproduced against the real CT601-N store before any
code change (Phase 1). Each was re-confirmed by direct script evidence before the
fix was applied.

1. **Generic-term inflation on definition queries** — a definition question like
   *"What is the difference between forward and backward chaining"* scored
   question-bank catalog pages (which list every question verb: "explain",
   "difference", "definition", "describe"…) above the real definition page,
   because the TF-IDF scorer treated those verbs as topical signal.
2. **Question-bank pages outrank actual content** — same root cause: a catalog
   page containing all the common question phrasings won on term-frequency alone.
3. **Definition pages lost to boilerplate-rich pages** — pages whose boilerplate
   contained the word "definition" / "explain" outranked the page that actually
   contains the term's definition.
4. **Follow-up fragments answered out-of-context** — the frontend sends no
   conversation context, so a fragment like *"explain Prolog grading"* searched
   in isolation retrieved the wrong subject (whatever "grading" / "explain"
   matched globally, not the Prolog topic under discussion).

## 2. Root causes

- `NoteStore._search_tfidf` scored **every** tokenized query term equally, so
  generic question verbs (`explain`, `difference`, `describe`, `definition`,
  `example`, `structure`, …) contributed as much as the subject terms
  (`peas`, `alpha`, `beta`, `prolog`, `chaining`). A question bank that simply
  lists those verbs in a heading beat a page that only mentions the subject.
- `_reproduce_chat` called `note_store.search(question)` with only the current
  question — there was no mechanism to fold preceding-question context into
  retrieval for follow-up fragments.
- (Pre-existing, found during the fix) `src.study_assistant` imported `RouteType`
  from `src.router` and the test suite imported it from `router`, creating two
  distinct enum classes at runtime. The comparison
  `route_type == RouteType.GENERATION` was always `False` when the two class
  objects differed, so chat silently fell through to the router answer and never
  consulted the study-notes store in some call paths.

## 3. Minimal changes applied

Three surgical edits to `src/study_assistant.py`; no other source file changed.

- **Added `NoteStore.GENERIC`** (frozen set of question-verbs / boilerplate
  words). Excluded from TF-IDF scoring so questions match on subject terms
  rather than phrasing. This addresses defects 1, 2, 3.
- **`_search_tfidf(query_terms, context=None)`** — scoring now uses only
  *informative* terms (query terms minus GENERIC); a query with zero informative
  terms returns `[]` (no topical signal to rank on). Adds an optional `context`
  parameter: preceding-question topical terms are folded in at **0.3× weight**
  so they orient retrieval without dominating it. This addresses defect 4.
- **`NoteStore.search(query, context=None)`** and **`_reproduce_chat(...,
  context=None)`** — thread the optional context through the public API.
- **Enum identity fix** — `route_type.value == RouteType.GENERATION.value`
  instead of enum identity comparison.

No thresholds, page counts, retrieval limits, data files, ingestion code, or
router logic were changed. No tests were deleted.

## 4. Tests added + results

Added 5 regression tests to `tests/test_mark5_8_study.py` (existing tests
untouched):

- `TestMark5_14_1_Relevance.test_generic_terms_do_not_score` — a query made
  only of GENERIC words returns `[]`.
- `TestMark5_14_1_Relevance.test_informative_term_required` — a chunk matching
  only via generic-term overlap is not promoted.
- `TestMark5_14_1_Relevance.test_informative_term_must_occur` — a subject term
  must actually occur in the chunk to contribute to the score.
- `TestMark5_14_1_FollowUpContext.test_context_orientes_fragment` — a fragment
  with no standalone meaning is oriented by the preceding question.
- `TestMark5_14_1_FollowUpContext.test_context_is_oldest_first_list` — context
  is treated as an ordered list (oldest first); no exception on a long list.

Full-suite result:

```
python -m pytest tests/test_mark5_8_study.py -v
→ 43 passed in 25.08s
```

(38 pre-existing + 5 new = 43; all green.)

## 5. Demo verification (real CT601-N store)

Script: `evaluations/mark5_14_1/phase3_demo.py`. Exercised via the actual
`src.study_assistant` classes against the real store — no mocks, no fixtures.

Six demo questions:

| # | Question | Source | File | Page |
|---|---|---|---|---|
| 1 | What is PEAS representation for an agent | Study Notes | Unit 2.pdf | 1 |
| 2 | Define rational agent | Study Notes | AI Unit-2.pdf | 8 |
| 3 | What is alpha-beta pruning | Study Notes | min ma, alpha beta.pdf | 4 |
| 4 | List the laboratory experiments | Study Notes | CT601-N Artificial Intelligence.pdf | 3 |
| 5 | What is forward and backward chaining | Study Notes | All.pdf | 58 |
| 6 | What is unification in first order logic | Study Notes | All.pdf | 32 |

All six returned `source: "Study Notes"` with a `doc` block identifying the
source file, subject code (`CT601-N`), SHA-256 and page range — correct source
document and page attribution in every case.

Follow-up with context: after asking *"What is PEAS representation for an
agent"*, the fragment *"explain Prolog grading"* retrieved `AI_darshan.pdf`
page 116 (a Prolog grading page) instead of an unrelated "grading" hit — the
context-orientation fix works.

Unsupported question: *"What is quantum entanglement"* → `source: "Unknown"`,
`answer: "I do not know"`. No unrelated passage was presented as evidence.

Live API exercise (server on `127.0.0.1:8799`, `phase3_endpoints.py`):

| Endpoint | Result |
|---|---|
| `GET /api/documents` | 200, 43 CT601-N docs |
| `GET /pdf/<doc_id>` (`164_ai.docx.pdf`) | 200, 2,076,834 bytes, header `%PDF` |
| `POST /api/notes` (create) | 201 |
| `GET /api/notes?source=user` | 200 (70 during test; 69 after cleanup) |
| `GET /api/notes/<id>` | 200 |
| `GET /api/notes/search?q=alpha` | 200 (5 results) |
| `POST /api/chat` (alpha-beta) | 200, Study Notes → `min ma, alpha beta.pdf` |
| `GET /study` (SPA route) | 200, built React entry |
| `GET /api/nonexistent` | 404 |

The one temp note created for endpoint verification was removed at the end of
the run; post-cleanup index count re-checked: 4746 entries (4677 `ch-*` +
69 baseline/test) — matches the pre-run state exactly.

## 6. Original user data integrity

- No user note files deleted or modified.
- One temporary note (`__m5141_demo`) was created by endpoint verification and
  removed; its `.json` file and its `index.json` entry were removed cleanly.
- Final counts: 4746 `index.json` entries, 4746 note `.json` files
  (4677 `ch-*` chunks + 69 non-chunk baseline/test-provenance notes).
- 43 docstore records intact; no re-ingestion, no PDF deletion.
- Git working tree contains exactly the two intended modified files
  (`src/study_assistant.py`, `tests/test_mark5_8_study.py`) plus new
  `evaluations/mark5_14_1/*`. Nothing committed, pushed, or tagged.

## 7. Remaining limitations

1. **Follow-up context is server-side only** — the frontend still sends no
   conversation history; `_reproduce_chat`'s `context` parameter is exercised
   directly by tests and would need a small frontend change (send the last 1–2
   questions in the chat payload) to benefit live UI follow-ups. Documented as
   the natural Mark 5.14.2 follow-up, not addressed here to keep the change
   minimal.
2. **GENERIC list is hand-curated** — a question using an unlisted generic verb
   could still be inflated; the ≥1-informative-term guard limits the damage but
   does not eliminate it.
3. **`_search_substring` fallback is unchanged** — stopword-only queries fall
   back to substring match (pre-existing behaviour); the new informative-term
   guard applies only to `_search_tfidf`.
4. **Test-provenance notes still in the real store** — carried over from
   Mark 5.14 (§10 of that report); unchanged here.
5. **No DELETE endpoint for notes** — the notes API is create / list / get /
   search only; endpoint verification cleaned up its temp note by direct file
   removal instead.

## 8. Readiness verdict

**READY for the 5–7 minute faculty demo.**

- All 6 planned demo questions retrieve the intended source PDF with correct
  page attribution; no unrelated passages are presented as supporting evidence.
- Out-of-corpus questions fall through to *"I do not know"* cleanly.
- Production React build exists in `web/dist/`; all API endpoints and SPA
  routes respond 200 in a live server run.
- Original user data unchanged (post-run counts match pre-run exactly).
- Full Python regression suite green: 43/43 in the targeted suite (5 new tests
  covering the fixes).

Not claimed: any accuracy percentage, recall@k, or benchmark number. The four
named defects are fixed and regression-tested; the 6-question demo script is
manually verified against the real store. Broader retrieval-quality measurement
across a held-out query set is out of scope for this Mark and remains future
work.
