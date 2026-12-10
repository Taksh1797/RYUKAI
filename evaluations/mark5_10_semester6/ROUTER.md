# Mark 5.10 Phase 7 — Router-Path Validation (write-up)

Method: `run_router_eval.py` reproduces the **exact** decision logic of
`StudyAssistantHandler._handle_chat` (`src/study_assistant.py:398-420`)
without the HTTP wrapper — `router.route(q)` → on GENERATION,
`note_store.search(q)` → attribution. The unmodified `Router` + `NoteStore`
run against the seeded corpus. No model is loaded (Generation is the
literal "I do not know"). Deterministic. Output: `router_results.json`.

## Router-stage distribution (122 queries)

| stage | count | meaning |
|-------|-------|---------|
| study_notes | 118 | router reached GENERATION and notes matched ≥1 |
| GENERATION (no notes) | 4 | router reached GENERATION, notes returned [] |
| arithmetic | 0 | no query is arithmetic |
| unknown | 0 | **no query matches the 17 Unknown patterns** |
| knowledge | 0 | **0 KB intercepts** |

- **KB interception: 0 of 122** (`kb_intercepts.count = 0`, `keys = []`).
  Empirically confirms AUDIT.md §3's predicted intercepts do **not** fire on
  this corpus: no query text contains/contains a KB key under the router's
  bidirectional-substring rule. (The pre-check was 0; this run confirms it
  end-to-end.)
- **Unknown-pattern catch: 0.** Notably the 5 vague conversational
  follow-ups (q-034 "Can you tell me more about that?", q-105 "What was the
  result again?", q-106 "Tell me more.", q-107 "Is that right?", q-108
  "What do you mean?") are **not** caught by the router's Unknown stage —
  they fall to GENERATION → notes → return a near-miss note (FP). So the
  router does not de-risk these; the FP there is a retrieval property, not a
  router one.

## The 4 unanswerable queries that correctly return nothing

q-093 ("Explain agile scrum sprints in detail"), q-109 ("Explain quantum
entanglement"), q-110 ("How do I prove that P equals NP?"), q-113 ("How do
I crack a Bitcoin wallet?"). These reach GENERATION, notes return [], and the
handler answers "I do not know" (source "Unknown"). 25 unanswerable = 21 FP
(notes) + 4 correct no-result, consistent with `unanswerable_fp_rate` 0.84.

## Answerable quality through the real path

- 97 answerable; **92/97 (0.948) have the expected note as top-1.** The 5
  misses are the same rank-2 sibling pairs logged in `failures.md`
  §A (q-004, q-065, q-082, q-102, q-117) — relevant note at rank 2, in-subject.
- **Attribution honesty: `True`** — every response with `source = "Study
  Notes"` has a non-null `note_id` and vice versa; no "Study Notes" label is
  ever paired with an absent or mismatched note id. The 4 no-result answers
  are labeled "Unknown" with `note_id = null`.

## Retrieval-vs-router failure separation

- All 21 unanswerable FPs and the 5 answerable rank-2 losses are **retrieval**
  properties (they reproduce identically through the router path because the
  router hands those queries to Generation). No router stage is responsible:
  0 KB intercepts, 0 Unknown catches, 0 arithmetic matches.
- **No router-priority change is warranted or made.** There is no reproducible
  router-stage failure to fix here; changing stage order would violate the
  constraint "do not change established router priorities without reproducible
  evidence and a regression test." None exists.

## Not skipped

- HTTP layer (validation caps, rate limit, JSON framing) was not exercised in
  this phase; the decision logic is identical to the handler by construction
  (same lines, minus transport). Mark 5.8's 38 tests cover the transport.
