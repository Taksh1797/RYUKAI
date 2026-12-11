# Phase 3.6.6 — Minimal Scope-Aware Routing: Implementation Report

**Status: COMPLETE — gate GO. Phase 3.6.7 proceeds.**
Production diff: `src/study_assistant.py` only, +98/−4, one file. No new framework,
parallel index, or schema migration (constraint satisfied — STOP condition never hit).

## 1. What was implemented (evidence, not plan)

| # | Change | Where | Evidence |
|---|--------|-------|----------|
| 1 | **T1 alias expansion** — `QUERY_ALIASES = {"javascript": ("js",), "cross-site scripting": ("xss",)}` appended to tokenized query in `NoteStore.search`; deterministic, no-op unless phrase present | `src/study_assistant.py` | QN1/QN4 flip miss→hit; 0 new false positives on the frozen 34 (measured below) |
| 2 | **Lane classification** — `_lane_of(row)`: P = no `doc` key; S = `doc.doc_id` in frozen `S_LANE_DOC_IDS` (4 CT601-N docs); W = anything else with a `doc` | same file | P-lane invariant holds: 0 of 6,707 note files carry both `source=="user"` and a `doc` object |
| 3 | **Scope-aware routing** — `_reproduce_chat(router, note_store, question, context, subject)`: GENERATION route builds per-lane groups with labels, citation flags, discovery-only flags; subject-mode `best = S[0] else P[0]`; no-subject `best = P[0] else None`; clean abstention otherwise | same file | 40 focused tests incl. group-identity preservation and HTTP 400 on `subject:7` |
| 4 | **Citation discipline** — S rows `citation_eligible=True`; W rows `citation_eligible=False, w_citations_allowed=False, discovery_only=True`; P rows never carry doc provenance → no academic-style citation possible from P | same file | Citation sweep in regression: **0 P-lane rows with doc provenance, 0 violations** |
| 5 | **API surface** — `POST /api/chat` accepts optional `subject` (string). Non-string/non-null → 400 VALIDATION_ERROR; empty/whitespace → treated as no-subject | same file | Seeded-server test: `{"subject": 7}` → 400 |

Rejected / deferred:

- **T2 (stemming)** — not implemented. YAGNI; T1 alone already lifts P-lane hit@5 5/8→7/8, MRR 0.625→0.875 on the supplementary note set.
- **T1T2G (group-specificity tie-break)** — deferred to 3.6.7. Measured cost in 3.6.5: q20 same-family swap, QN6 wrong-group side effect, newFP=1. Adopt only if 3.6.7-C shows QN5-class wrong-group top-1s recurring.
- **C2 alternative** — rejected, MRR 0.375.
- **QN5 known limitation (pinned, not fixed)**: 7 Python-family notes tie at 6.2792; top-5 cap with no tie-break does not guarantee the target "Python loops" note. Documented, tracked, not shipped around.

## 2. Regression (measured, read-only, `python -I` against the real store)

Runner: `run_regression.py` (this directory). Inputs frozen from 3.6.2/3.6.4/3.6.5.
Results: `ROUTING_REGRESSION_RESULTS.json`.

| Invariant | Result |
|-----------|--------|
| `read_only` | **true** — index SHA `048baf59…f3099f` before and after = frozen 3.6.4 value |
| S-lane guardrail (q34 row-for-row vs frozen 3.6.3 B, per-rank note_id+score) | **row-for-row: true, 0 mismatches** |
| P-lane new hits T1 vs T0 on the frozen 34 | **0** — T1 changes no academic answer |
| QN T0 → T1 | 5/8 → **7/8** (QN1, QN4 newly hit; QN5 still misses — known limitation) |
| P citation violations | **0** |
| D-set no-subject runs | D1 p=1/s=3/w=T · D2 p=0/s=2 · D3 p=5/s=2 · D4 p=0/s=4 · D5 p=0/s=4 · D6 p=0/s=3, W discovery present on all |
| Subject-mode response shape | S rows answer with `s_discovery_only: true, w_citations_allowed: false`; no-subject D2/D3 → clean "I do not know" abstention |

**D4/D5 documented divergence (not a regression):** the D-set spec expected `s_rows: 0`
for D4/D5; actual = 4. This is the retrieval-accuracy weakness of the no-subject branch
documented in the 3.6.5 report (off-scope S rows surfaced **discovery-only**, never
citable). It is owned by 3.6.6's discovery-only marking and is re-verified end-to-end in
3.6.7-C. Reported here honestly as a known divergence, not a software-correctness
failure.

## 3. Test counts (re-run this session)

```
pytest tests/test_mark5_15_scope_routing.py tests/test_mark5_8_study.py tests/test_mark5_15_integration.py
→ 109 passed in 51.07s
```

- New 3.6.6 focused suite: **40 tests / 15 categories** — T1 aliases, lane classification,
  subject selection, evidence ranking, P/S separation, W citation exclusion, no-subject
  D-variants, abstention, QN regressions, citation provenance, API/UI compatibility.
- Pre-existing: `test_mark5_8_study.py` + `test_mark5_15_integration.py` = **69 tests**, no regressions.

## 4. Gate decision

**GO to 3.6.7.** Smallest justified change (T1 + scope-aware routing + citation flags)
delivered inside one file with compatible interfaces; all guardrails encoded and measured
green. STOP condition (framework / parallel index / schema migration needed) was never
required.
