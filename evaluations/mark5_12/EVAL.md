# Mark 5.12 — Phase 5: Retrieval Eval on the Imported CT601-N Corpus

## What was measured

Retrieval quality of the **live** store (`~/.ryukai/notes`, 4,740 index entries:
4,677 document chunks from the Phase-4 import + 63 user notes) against a
manually reviewed eval set built **only from material that was actually
imported**. No extraction quality is scored here — extraction is covered by
Phases 3/4 (`INGEST.md`). These two failure classes are kept separate.

## Grounding procedure (no invented expectations)

1. Every topic keyword was searched across the extracted page text of all 43
   docstore records (`~/.ryukai/docstore/docs/<doc_id>.json` → `pages[]`).
   Expected `(doc_id, pages)` pairs were recorded only where the topic text
   was present on that page.
2. After the first eval run, every expected pair was re-verified with a
   per-topic keyword check. 16 pairs flagged for inspection; all resolved as
   one of: (a) valid page with a different surface phrase (e.g. "What is AI?",
   "alpha-beta cutoffs", "depth-limited"), or (b) a genuine mis-grounding.
3. Two mis-groundings corrected and the eval re-run:
   - `u6-frames`: `All.pdf` p84/88/89 removed — those are IEEE RDF /
     Semantic-Web tutorial pages where "frame" matched "framework"/"spotlight",
     not frames knowledge-representation. Kept source: the Deepali Jain
     UNIT-6 doc p2–4 (OCR-degraded; extraction quality noted in INGEST.md).
   - `u3-astar`: `Unit 3.pdf` p29/32–34 removed — that span is the
     greedy/UCS section, not A*. Kept: the dedicated `…aostarsearch…`
     lecture p2 + the 8-puzzle A* example on Unit 3 p12.

## Eval set

`EVAL_SET.json` — 31 queries: 27 answerable (definitions, algorithm
procedures, comparisons, NL paraphrases, multi-concept, similar-concepts-
across-topics, spanning U1–U7 plus reference-material U8 topics) and 4
no-supporting-material queries (quantum entanglement, CE602 syllabus, April
2022 exam paper, office hours — all verified **absent** from the corpus).
Each answerable query records expected `doc_id` + `pages`; relevance of a
top-5 hit = its `doc` block's `doc_id` and `page_start` match an expected pair.

Metric definitions are identical to Mark 5.11's `run_eval.py`
(`evaluations/mark5_11_ct601/run_eval.py`): P@5, R@5, Hit@5, MRR,
no-result rate, unanswerable-FP rate, attribution correctness.
Runner: `evaluations/mark5_12/run_eval.py` (queries the live store in place;
relevant universe for R@5 taken from live docstore chunk records).

## Results (`eval_results.json`)

| Metric | Mark 5.12 (live corpus) |
|---|---|
| Queries (answerable / unanswerable) | 31 (27 / 4) |
| P@5 | 0.2864 |
| R@5 | 0.1343 |
| Hit@5 | 0.7037 (19/27) |
| MRR | 0.4568 |
| Answerable no-result rate | 0.0 |
| Unanswerable FP rate | 1.0 (all 4 returned ≥1 hit) |
| Attribution correctness | 1.0 (every returned hit carries a valid doc block) |

Per-query detail is in `eval_results.json` (`per_query` rows).

### Retrieval failures (answerable, no expected hit in top-5) — 8

`u1-def-ai`, `u3-compare-bfs-dfs`, `u3-astar`, `u3-uniform-cost`,
`u4-par-pruning`, `u6-frames`, `u7-backtracking`, `multi-search`.
Pattern: generic-word queries ("compare BFS and DFS", "walk through minimax"
competes with the exam banks), and topics whose supporting material is
OCR-degraded (UNIT-6 frames doc). These are **retrieval** limitations,
reported as-is; no tuning was applied after seeing the set (no
post-hoc parameter changes).

### Unanswerable queries

All 4 returned hits (FP rate 1.0). This is expected behaviour of TF-IDF-lite
on a 4,677-chunk corpus: common words ("exam", "office", "topics",
"questions") always find *something*. The app has no out-of-domain
classifier; out-of-scope questions get plausible-looking hits. Reported, not
hidden.

## Comparison with Mark 5.10 and Mark 5.11 — genuinely comparable only with these caveats

| | Mark 5.10 (ct601 subset) | Mark 5.11 ct601 | Mark 5.12 (this) |
|---|---|---|---|
| Store | 7-subject temp store, 122 queries | **single** syllabus doc, 22 chunks, temp | **live**, 4,677 doc chunks + 63 user notes |
| Eval set | 22 ct601 queries (17 answerable) | 22 queries (15 answerable) | 31 queries (27 answerable) |
| P@5 | 0.1545 | 0.7333 | **0.2864** |
| R@5 | 0.7727 | 0.252 | **0.1343** |
| Hit@5 | 1.0 | 1.0 | **0.7037** |
| MRR | 0.9706 | 0.9667 | **0.4568** |
| Unans-FP | 0.6 | 0.7143 | **1.0** |

Caveats (why no "improvement" is claimed):

1. **Different task difficulty.** Mark 5.11's store held 22 chunks of one
   document, so Hit@5=1.0 / MRR≈0.97 is nearly trivial; this eval searches
   4,677 chunks across 43 documents. The low P@5/MRR here reflects a much
   harder retrieval task, not regression.
2. **Different eval sets.** Query texts and expected-page schemes differ;
   per-query numbers are not interchangeable across runs.
3. **R@5 denominator differs.** 5.11/5.12 compute R@5 over the expected
   docs' chunk sets (large denominators: e.g. minimax = 30 chunks); Mark
   5.10's `r5` used its own query-set scheme. Only Hit@5 and the FP rate are
   directly comparable, and even those assume similar query difficulty.
4. **Direction of change is informative, not a win/loss:** P@5/MRR/Hit
   drop vs 5.11 (harder task, as above); R@5 also drops; the unans-FP rate
   rises to 1.0 (corpus large enough that out-of-domain words always hit).
   The one metric that *held* at 1.0 is **source-attribution correctness** —
   every returned hit carries a valid, consistent `doc` block (doc_id,
   1≤page_start≤page_end, filename), which is the traceability property this
   mark was built to add.

No improvement over Mark 5.11's numbers is claimed, and none can be claimed:
the baselines were not run against this store, and re-running them here
would not be the same experiment.

## Conclusion

The imported corpus is searchable and **fully traceable**: zero no-result
failures on answerable queries, and 100% of returned hits carry valid
provenance. Precision-on-top-5 is weak (0.2864) and the retrieval engine
cannot refuse out-of-domain questions (FP 1.0) — both reported limitations
for future marks, not defects masked here.
