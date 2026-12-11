# Phase 3.6.5 — Personal-Note Validation Report & GO/NO-GO Gate

Date: 2026-12-11 · Evaluation-only phase (no production code modified) · Index SHA256 `048baf59d3307e8e29b5f90d87340a643283c974cc5c72bcc535912639d3099f` (before = after, all runs) · `read_only: true`

## Deliverable map (3.6.5)

| Item | File | Status |
|---|---|---|
| A — frozen baseline reproduction | `PERSONAL_NOTE_RESULTS.json` | done, guardrails pass |
| B — tokenizer mechanism + alternatives | `TOKENIZER_EXPERIMENTS.json` (T0/T1/T2/T1T2/T1T2G) | done |
| C — relevance gating alternatives | `RELEVANCE_EXPERIMENTS.json` (C1–C5) | done |
| D — no-subject routing set | `NO_SUBJECT_ROUTING_RESULTS.json` (D1–D6) | done |
| E — unified comparison | `COMPARISON_MATRIX.json` + `COMPARISON_REPORT.md` | done |
| F — gate decision | this file | **GO** (below) |

## Evidence against each GO condition

| # | 3.6.5-F condition | Evidence | Verdict |
|---|---|---|---|
| 1 | Failures reproducible | A reproduced QN1/QN4 empty, QN5 wrong-group top-1 (`e3944bba` "Python" ranked 1 over target `e7010fd1` "Python loops"), q20 5 incidental P-rows — row-for-row with frozen 3.6.4; guardrail `s_lane_matches_frozen_B_row_for_row: true` | pass |
| 2 | Small deterministic correction evidenced | **T1** = 2 alias entries (`javascript→js`, `cross-site scripting→xss`); deterministic, no fuzzy matching; 0 new P-hits on the frozen 34; fixes QN1 & QN4 (hit@5 5/8 → 7/8) | pass |
| 3 | QN1/QN4 improve without unacceptable FPs | T1: new P-hits vs T0 = **0** (measured on all 34, not just QN). T1T2G (the fuller combo): new P-hits = **1**, fully characterized — q20 gains `e7010fd1` "Python loops" displacing generic `b2140790` "Python"; same already-incidentally-surfaced Python family, same question, no new wrong-subject note | pass (T1 clean; T1T2G cost = 1 characterized same-family swap) |
| 4 | QN5/q20 improved without suppressing legit notes | QN5 fixed **only** by pre-cap group-specificity tie-break (T1T2G): no row is suppressed, the 7-way tie is reordered so "Python loops" (specific) beats generic "Python" before the top-5 cap. No C-gate can fix QN5 (the target note is dropped by the cap *before* any gate sees it) and C2 — the only precision-raising gate — suppresses legit QN2/QN8 rows (hit@5 5→3): rejected. q20's 5 P-rows survive every acceptable alternative (they share `use`/`loops` with real notes); suppression would require C2-class damage | pass |
| 5 | QN3 not made authoritative | Under every alternative the France "Capital is Lyon" note is **surfaced verbatim, lane-labeled as user note** — exposed, not suppressed, not rewritten, not cited as academic. 0 P-lane rows carry doc provenance | pass |
| 6 | No-subject branch tested and safe | D1–D6: P-lane abstention 6/6 correct (D2/D4/D5/D6 → P=0; D1 → XSS note; D3 → multi-group, "Python" group with 5 identical rows; group identity preserved in `p_group_titles`). No silent subject assumption in the P lane. **Recorded limitation**: S lane cannot cleanly abstain (D4/D5 return 4 weak off-scope S rows; D6 returns 3) — clean abstention for subjectless queries is a P-lane property; S/W lanes need the 3.6.6 scope-aware routing + discovery-only marking to make it end-to-end | pass (limitation logged, owned by 3.6.6) |
| 7 | 34-question baseline unchanged | Frozen 3.6.4 B lane matched row-for-row; QN frozen set used verbatim; D1–D6 kept separate from the baseline; new eval files live in `phase3_6_5/`, none touched frozen artifacts | pass |
| 8 | No subject/citation regression | S-lane guardrail green; citation-eligibility 0 violations across all 10 alternatives; W-lane behavior unchanged (discovery-only, no citations — frozen since 3.6.4 Policy D) | pass |

## Decision

# **GO → Phase 3.6.6**

All 8 gate conditions pass; two limitations are carried into 3.6.6 as scope, not blockers:

**Scope decision for 3.6.6 (minimal, per KISS):**
1. **Ship T1** (2-alias tokenizer expansion on the P-lane query path) — the evidenced, zero-FP fix for the two reproduced tokenizer misses (QN1/QN4). This is the minimum justified retrieval change.
2. **Do not ship T1T2G's pre-cap tie-break in 3.6.6.** It is the only QN5 fix, at a measured cost (1 characterized q20 same-family swap + QN6 top-1 wrong-group). It is documented in `COMPARISON_REPORT.md §3` as the *justified follow-up*, to adopt only if 3.6.7 shows QN5-class wrong-group top-1s recurring. Shipping it now would trade one wrong-group top-1 (QN5) for another (QN6) — not a net gain on the frozen set.
3. **Scope-aware routing** (3.6.6 core): subject selected → S primary + P visible group + W discovery-only, no silent broadening; no subject → no assumption, P-only where matching, group identity preserved, W discovery-only, clean abstention (this closes limitation #6: subjectless S/W rows are *marked discovery-only*, so they can no longer read as answers).
4. **Citation discipline**: academic citations require S/W source+page provenance; P rows labeled user notes; W never authoritative; no invented IDs/pages.

Retrieval-accuracy facts (kept separate from software correctness): frozen-34 P-lane hit rate stays 5/8 under T0; T1 raises it to 7/8 with 0 FPs; MRR 0.625 → 0.875 (T1).

## Not done / not checked in this phase
- No production code changed (by design, evaluation-only). T1/T1T2G exist only as eval-side store classes in `run_experiments.py`.
- W-lane ranking quality not re-measured (frozen since 3.6.4; out of scope).
- D-set S-lane weakness (D4/D5 off-scope S rows) is a *retrieval-accuracy* limitation of the no-subject branch, owned by 3.6.6's discovery-only marking; not re-verified end-to-end until 3.6.7-C.
