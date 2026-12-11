# Phase 3.6.4 — Explicit Retrieval Routing Experiment

Read-only evaluation phase of Mark 5.15. No production code, index, docstore,
note, registry, OCR or schema changes were made. Machine results:
`phase3_6_4/ROUTING_RESULTS.json`; raw rows: `phase3_6_4/RAW_ROUTING_RESULTS.json`;
policy comparison: `phase3_6_4/ROUTING_COMPARISON.md`.

**Verdict: CONDITIONAL** (rationale at the end).

---

## 1. Corpus accounting (Phase 0)

NoteStore index `~/.ryukai/notes/index.json`: 6,707 entries.
Hypothesis **1,961 + 4,677 + 69 = 6,707 SATISFIED; 0 unclassifiable**
(`CORPUS_ACCOUNTING.json`, produced by `corpus_accounting.py`).

| Lane | Count | Identification (metadata only) |
|------|-------|--------------------------------|
| S — selected subject | 1,961 | `doc.doc_id` ∈ {046, 047, 052, 057} and `subject_code == CT601-N` |
| W — wider corpus | 4,677 | has `doc` object, `doc_id` outside the four (43 distinct docs, all `CT601-N`) |
| P — personal notes | 69 | `source == "user"`, no `doc` object, `created` populated |

Per-doc S split: 046=255, 047=13, 052=59, 057=1,634. Personal-note ownership
was **not** inferred from filenames or content; the `source`/`doc`/`created`
metadata cleanly separates the 69 user notes from all document chunks, so
**Lane P is SUPPORTED** — no lane had to be declared unsupported.

Scope nuance: all 47 docstore records carry subject code `CT601-N`; "outside
CT601-N" in this experiment means outside the 4-doc selected-subject scope,
not outside the subject code. Lane W results are same-subject wider evidence
and are never treated as CT601-N-supported.

## 2. Lane membership and policies

- **A — global** (existing production behavior): universe 6,707.
- **B — subject-only**: universe S = 1,961. Row-identical to frozen 3.6.3 Mode B.
- **C — S + P as separate result groups**: S scored, P scored, scores never merged.
- **D — dual-context**: S primary (its own citations), P separate group, W a
  discovery-only lane with `w_citations_allowed = false`. No-subject queries
  keep global behavior — **not exercised by the 34-question set** (all 34 name
  CT601-N sources); that branch remains untested.

Guardrails: the runner re-derived global and S lanes from the live index and
asserted row-for-row equality (`note_id`, `score`, `source`) with the frozen
3.6.3 `RAW_MODE_RESULTS.json` before any D/C computation; both asserts passed.

## 3. Metric definitions and denominators

Per lane, per policy; lanes are never merged.

- **Hit@k** — fraction of the 30 answerable questions with a correct row at
  or above rank k.
- **Precision@5** — correct rows ÷ slots actually returned on answerable
  questions: A = 8/133; B = C-S = D-S = 36/98.
- **Recall@5** — expected (source, page) pairs covered ÷ 60 total pairs.
- **MRR** — reciprocal rank of first correct row, over the 30 answerable questions.
- **Page attribution** — correct-page rows ÷ rows whose source is an expected
  source: A = 8/12; B = 36/62.
- **Unanswerables** (4) tracked separately: class D = correct abstention with
  no surfaced material; class E = out-of-scope/supporting material surfaced.
- **Outside-scope detection (D only)** — from W/P lane content; W rows never
  count as correct CT601-N retrievals; a scoped no-result is never counted as
  proof of corpus-wide absence.
- **Personal-note metrics** — over QN1–QN8 (separate set, ≤10 allowed, each
  derived from an actual note with its note identifier and supporting excerpt):
  note retrieval hit rate, top-1 correct note attribution, relevant-passage
  rate, incorrect/misleading note retrieval, global-lane reachability.
- P-lane on the frozen 34: 5 slots total (all q20). W-lane on the frozen 34:
  151 slots (non-empty for all 34 questions).

## 4. Results

### 4.1 CT601-N side (B / C-S / D-S lanes, row-identical)

| Metric | A (global) | B (S-only) |
|--------|-----------|-----------|
| Hit@1 / @3 / @5 | 1 / 5 / 7 | 14 / 23 / 24 |
| Precision@5 | 8/133 (0.0602) | 36/98 (0.3673) |
| Recall@5 | 8/60 (0.1333) | 32/60 (0.5333) |
| MRR | 0.1094 | 0.625 |
| Classes A / B / C | 5 / 2 / 23 | 18 / 6 / 6 |
| Unanswerable D / E | 1 / 3 | 4 / 0 |
| Page attribution | 8/12 | 36/62 |
| Rows outside selected-subject scope (answerable Qs) | **118** | 0 by construction |

Both reproduce the frozen 3.6.3 values exactly (echo check PASS in the judge;
guardrail asserts row-identity in the runner).

By category (B lane): algorithm_procedure 4/4 class A; cross_source q17 A,
q18 B, q19 A, q20 B; multi_page_evidence q25 B, q26 B, q27 B, q28 C;
direct_factual / definition_terminology / conceptual_explanation each 4 A + 1 C
(q02, q07, q15); comparison q16 C, q33 C, q34 B.

**q16 / q28 / q33 (wrong in-scope pages):** class C even in the S lane —
in-scope rows returned, but on the wrong pages (q16: 5 rows, 0/3 pairs;
q28: 4 rows, 0/4 pairs; q33: 2 rows, 0/1 pair on p38). Under policy D these
become reportable: "not verified within CT601-N; related material exists in
other CT601-N-subject documents" (W lane surfaces the genuinely relevant
material, e.g. chaining and local-maxima/plateau chunks in other docs).

### 4.2 Outside-scope behavior (D only)

| Q | B-lane class | W-lane signal | D verdict |
|---|--------------|---------------|-----------|
| q29 PEAS | D | 4 rows incl. "Unit 2: Intelligent Agents PEAS" | outside_scope_material_surfaced |
| q30 agent types | D | 5 rows incl. "Types of AI Agents … five classes" | outside_scope_material_surfaced |
| q31 Wumpus | D | 4 rows incl. "Wumpus World" explanations | outside_scope_material_surfaced |
| q32 backpropagation | D | 4 rows, ANN-adjacent only, **no backprop terms** | wider_rows_present_unrelated |

q32 is the honesty case: the wide search did not surface supporting material,
so a "not found anywhere" claim is not disproved — but the experiment does not
either; the reportable statement is "not found within the selected subject; the
wider search found no counter-evidence."

### 4.3 Personal notes

Frozen 34: Lane P returned rows for exactly one question — q20 (water-jug /
search problem): 5 slots, all the generic Python "Use for loops for iteration"
notes. That is an **incorrect note retrieval**: incidental token overlap,
unrelated to the question.

Supplementary QN1–QN8 (each from an actual note; content never invented):

| QN | Target | P-lane outcome |
|----|--------|----------------|
| QN1 JS `for...of` | specific JS note | **miss** — 0 P rows ("for...of" tokenizes poorly) |
| QN2 Future group | 30 Future notes | hit, correct top-1, passage verbatim |
| QN3 France capital (MISLEADING note) | 30 France notes | hit, correct top-1; "Capital is Lyon" surfaced verbatim |
| QN4 XSS note | 1 XSS note | **miss** — 0 P rows (markup tokenizes poorly) |
| QN5 "Python loops" (1 note) | the single specific note | **wrong-group top-1** — 6 generic "Python" notes beat it |
| QN6 Python group | 6 Python notes | hit, correct top-1 |
| QN7 JS probe (JS vs Python) | JS note | hit; JS top-1; no Python contamination |
| QN8 "future" word | Future group | hit, correct top-1 |

Rates: note retrieval hit **5/8**; top-1 correct attribution **5/8**;
relevant passage **5/8**; global-lane reachability **2/8** (only QN6/QN7).
QN3 is the misleading-note test and the lane behaved correctly: it surfaced
the user's record verbatim and did not correct it — correction belongs in the
answer layer, not in retrieval.

## 5. Failure analysis

1. **Global lane buries the subject.** A's P@5 (8/133) vs B's (36/98): the
   4,677-chunk W universe swamps the 1,961 selected-subject chunks. 118
   answerable-question rows in policy A sit outside the selected-subject scope
   — the mislabel risk the routing design removes.
2. **Wrong in-scope pages persist inside lane S** (q16, q28, q33): scoping
   fixes the source universe but not page-level precision; D's discovery lane
   is the mitigation, since W holds the relevant material for all three.
3. **P-lane tokenizer misses** (QN1, QN4): dotted/punctuation-heavy strings
   (`for...of`, `<script>alert(1)</script>`) tokenize poorly in the
   production tokenizer, so the specific notes are unrecoverable in the P
   lane. This is a retrieval-quality issue, not a routing one.
4. **Wrong-group top-1** (QN5): generic-titled notes ("Python") outrank the
   specific note ("Python loops") — title overlap dominates; a ranking detail,
   not a routing error (the specific note did retrieve).
5. **Incidental P-lane hit on the frozen set** (q20): 5 unrelated Python notes
   returned for a water-jug question; a P-lane hit rate of "retrieved the
   user's notes" is not the same as "the notes are relevant" — relevance
   requires the answer layer.
6. **No-subject query branch untested** — all 34 questions name CT601-N
   sources; D's "keep global behavior without a subject" path was not
   exercised in this set.

## 6. Regression and integrity verification (Phase 7)

- Frozen 3.6.2/3.6.3 artifacts: **12/12 unchanged** (hash check against
  `_phase0_frozen_artifact_hashes.json`).
- NoteStore index SHA256: `048baf59d3307e8e…` before and after the run;
  `read_only: true` recorded in the raw results.
- Git: HEAD `149656b`; working tree shows only the four known untracked
  evaluation/data directories — no production modifications.
- Docstore, personal notes, source registry, OCR artifacts: untouched
  (no writes attempted; runner opens the index read-only).
- OCR contamination: lane W/S document chunks carry no `format`/`ocr_engine`
  metadata (all `None`); the four S-lane docs (046/047/052/057) are the clean
  printed set per the corpus classification — no handwritten-OCR material can
  enter lanes S or P. No new extraction was run.
- Integration tests: `tests/test_mark5_15_integration.py` — **26/26 passed**
  (`python -I -m pytest tests/test_mark5_15_integration.py -q`).

## 7. Reproduction

All read-only; run from `D:\Ryukai`:

```
python -I evaluations/mark5_15_kb/phase3_6_4/corpus_accounting.py
python -I evaluations/mark5_15_kb/phase3_6_4/run_routing.py
python -I evaluations/mark5_15_kb/phase3_6_4/judge_routing.py
python -I -m pytest tests/test_mark5_15_integration.py -q
```

## 8. Product-behavior questions (Phase 6)

1. **Can subject retrieval remain primary without losing personal-note access?**
   Yes. Policies C and D keep S as the primary lane with its own citations
   while P is a separate, visible group. Nothing in the frozen 34 or QN set
   shows a personal note being displaced by subject retrieval; the reverse
   (notes surfaced incidentally, q20) is the only coupling observed.
2. **Can RYUKAI identify relevant outside-scope material without mixing it in?**
   Yes, with the display discipline: D's W lane surfaced the genuinely
   relevant PEAS/agent-types/Wumpus material for q29–q31 and was excluded from
   citations (`w_citations_allowed = false`). The identification is a
   reportable signal, not a citation source.
3. **Distinguish "not found in CT601-N" from "not found anywhere"?**
   Partially. The two are distinguished only when the W lane positively
   surfaces related material (q29–q31: yes). For q32 the W lane was
   non-contradictory but non-supporting, so the honest statement is "not
   found in the selected subject; wider search found no supporting material"
   — not "not found anywhere."
4. **Avoid false confidence from wrong in-scope pages (q16/q28/q33)?**
   Yes, structurally: S-lane failures become "not verified within CT601-N"
   rather than confident wrong-page citations, and D's W lane surfaces the
   relevant wider material so the answer layer can say where it actually is.
5. **Are current metadata fields sufficient for routing?**
   Yes — `source`, `doc` (with `doc_id`, `subject_code`, `page_start`/
   `page_end`), and `created` fully determine lane membership (0 unclassifiable
   of 6,707). No new metadata schema or source category is needed.
6. **Which policy is simplest and most reliable?**
   D: S primary, P separate, W discovery-only. It is B plus two read-only
   result groups and one flag — no scoring merges, no new index, no tuning
   beyond lane filtering (IDF over the lane universe, production constants
   otherwise).
7. **Is an implementation justified, or is additional evaluation required?**
   The routing structure is justified; three specific issues remain: (a) P-lane
   tokenizer misses (QN1/QN4), (b) wrong-group top-1 on P (QN5) plus the q20
   incidental hit — relevance gating in the answer layer, (c) the untested
   no-subject branch. These are bounded and testable; they do not invalidate
   the routing design itself.

## 9. Verdict: CONDITIONAL

A clearly separated policy (D) demonstrates reliable, reproducible behavior on
the frozen set — S lane matches the frozen 3.6.3 Mode B row-for-row, P lane is
metadata-reliably identified, W lane provides citation-safe out-of-scope
detection, and all integrity checks passed. It is not a clean PASS because
specific routing issues remain: personal-note retrieval quality (2 P-lane
tokenizer misses, 1 wrong-group top-1, 1 incidental frozen-set hit) and the
untested no-subject query branch. A successful experiment does not authorize
production implementation or Phase 3.7 automatically.

**Recommended next action (on approval):** a minimal, reviewable Phase 3.7
implementing policy D's display discipline (S primary / P group / W
discovery-only flag) plus a P-lane tokenization fix for dotted/markup
snippets, validated against this same frozen set before touching production.
No production code, index, note, registry or schema changes were made in this
phase; none are implied.

*Experiment stopped here as directed; Phase 3.7 not started.*
