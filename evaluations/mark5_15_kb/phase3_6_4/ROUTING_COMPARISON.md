# Phase 3.6.4 — Routing Policy Comparison

Evaluation-only. Policies A/B carry the frozen 3.6.3 rows (immutable); C/D add
Lane P (69 user notes) and Lane W (4,677 chunks of the other 43 CT601-N-subject
docs). Lane membership and identification: `CORPUS_ACCOUNTING.json`.
Machine-readable results: `RAW_ROUTING_RESULTS.json`, `ROUTING_RESULTS.json`.
Judgment conventions: `judge_routing.py` (single evaluator; correct row =
(source, page_start) in expected pairs; classes A/B/C for answerable,
D/E for unanswerable).

## Lane universes (Phase 0, hypothesis 1961+4677+69 = 6707 satisfied, 0 unclassifiable)

| Lane | Universe | Identification (metadata only) | Supported? |
|------|----------|--------------------------------|------------|
| S | 1,961 chunks, docs 046/047/052/057 | `doc.doc_id` in the four docs + `subject_code == CT601-N` | Yes (== 3.6.3 Mode B) |
| P | 69 user notes | `source == "user"`, no `doc` object, `created` populated; ownership NOT inferred from filename/content | Yes |
| W | 4,677 chunks of 43 other docs | has `doc` object, `doc_id` outside the four | Yes — but results are **not** CT601-N-supported evidence |

Scope note: all 47 docstore records share subject code `CT601-N`. "Outside
CT601-N" here means *outside the 4-doc selected-subject scope*, not outside the
subject code.

## CT601-N-side metrics (34-question set; per-lane, never merged)

| Metric | A (global) | B (S-only) | C-S | D-S |
|--------|-----------|-----------|-----|-----|
| Returned slots (answerable) | 133 | 98 | 98 | 98 |
| Hit@1 / @3 / @5 | 1 / 5 / 7 | 14 / 23 / 24 | 14 / 23 / 24 | 14 / 23 / 24 |
| Precision@5 (correct/returned) | 8/133 (0.0602) | 36/98 (0.3673) | 36/98 | 36/98 |
| Recall@5 (covered/total pairs) | 8/60 | 32/60 | 32/60 | 32/60 |
| MRR | 0.1094 | 0.625 | 0.625 | 0.625 |
| Classes A/B/C | 5 / 2 / 23 | 18 / 6 / 6 | 18 / 6 / 6 | 18 / 6 / 6 |
| Unanswerable D / E | 1 / 3 | 4 / 0 | 4 / 0 | 4 / 0 |
| Page attribution (correct rows / rows on expected sources) | 8/12 | 36/62 | 36/62 | 36/62 |
| Rows outside selected-subject scope (answerable Qs) | **118** | 0 (structurally) | 0 | 0 (W reported separately) |

Echo check: C-S and D-S are row-identical to B; A and B reproduce the frozen
3.6.3 values exactly (guardrail asserts row-for-row in the runner).

## Personal-note side (never merged into CT601-N metrics)

- Frozen 34: Lane P returned rows for **one** question only — q20 (5 slots, all
  five identical Python notes "Use for loops for iteration"). q20 asks about the
  water-jug problem, so this is an **incorrect note retrieval** on the frozen set:
  incidental token overlap, unrelated to the question.
- Supplementary QN1–QN8 (separate set, each derived from an actual note):

| QN | Query target | P-lane hit | Top-1 correct | Passage verbatim | Global lane reaches group |
|----|--------------|-----------|---------------|------------------|---------------------------|
| QN1 | JS "for...of" | miss (0 rows) | — | — | no |
| QN2 | Future group | hit | yes | yes | no |
| QN3 | France capital (MISLEADING) | hit | yes | yes | no |
| QN4 | XSS note | miss (0 rows) | — | — | no |
| QN5 | Python loops (single note) | miss — 6 generic Python notes returned | no | no | no |
| QN6 | Python group | hit | yes | yes | yes |
| QN7 | JS probe | hit, JS top-1, no Python contamination | yes | yes | yes |
| QN8 | "future" word | hit | yes | yes | no |

Rates: note retrieval hit 5/8; top-1 correct attribution 5/8; relevant passage
5/8; global-lane reachability 2/8. QN3 correct routing behavior = surface the
user's note ("Capital is Lyon") verbatim as the user's record; the lane does not
correct it, and that presentation stays in the answer layer.

## Outside-scope behavior (Policy D only; W evidence never cited as CT601-N)

| Q | Unanswerable class in B | W-lane signal (D) |
|---|--------------------------|-------------------|
| q29 PEAS | D (silent abstain) | PEAS/agent material surfaced in other docs → "evidence exists outside the selected subject" |
| q30 agent types | D | five-class agent material surfaced |
| q31 Wumpus | D | Wumpus explanations from another doc surfaced |
| q32 backpropagation | D | wider rows present but ANN-adjacent only, no backprop terms → do not overclaim; wide search does not surface supporting material anywhere |

Wrong-in-scope-page watch (q16, q28, q33 — class C under B): W lanes surface the
genuinely relevant material in other docs (chaining p51/p58; local-maxima/plateau
p2/p19; zero-sum/example lists p1/p47), so D can report "not verified within
CT601-N; related material exists in other CT601-N-subject documents" instead of
letting plausible-looking wrong pages carry the answer.

## Simplest reliable policy (Phase 6 answer, brief form)

D: Lane S as primary with its own citations, Lane P as a separate
personal-notes group, Lane W strictly as an out-of-scope discovery lane with
`w_citations_allowed = false`. No merged scores across lanes; no new metadata
fields (existing `source`/`doc`/`subject_code` fully determine lane membership).

Repro:
```
python -I evaluations/mark5_15_kb/phase3_6_4/corpus_accounting.py
python -I evaluations/mark5_15_kb/phase3_6_4/run_routing.py
python -I evaluations/mark5_15_kb/phase3_6_4/judge_routing.py
python -I -m pytest tests/test_mark5_15_integration.py -q
```
