# Phase 3.6.5-E — P-Lane Alternative Comparison (consistent queries / top-K / denominators)

Date: 2026-12-11 · Index SHA256 (before = after): `048baf59d3307e8e…` · read-only: yes · runner: `run_experiments.py` + `_agg365.py` → `COMPARISON_MATRIX.json`

## Denominator conventions (frozen, reused from 3.6.4)

- **Queries**: the 8 frozen QN questions (`phase3_6_4/SUPPLEMENTARY_NOTE_QUESTIONS.json`) plus the 34-question frozen set for regression/incidental-hit measurement. No new queries entered the baseline metrics; new D1–D6 no-subject cases are reported separately (§4).
- **Top-K**: 5 (production `RETRIEVAL_TOP_K`). Per-doc cap = 2 (P notes have no `doc` → cap is a no-op on P rows; all P rows survive).
- **P@5**: correct slots ÷ returned slots, **P-lane only**, slots never merged across lanes (3.6.4 `judge_routing.py` convention). Returned slots ≤ 5 per QN; group questions with N>5 identical notes: a group counts 1 correct slot when ≥1 group member is in top-5 (the group itself is the expected unit — its members are indistinguishable).
- **Recall@5**: per QN, fraction of the expected note set recovered in top-5 (group spec: 1/N_expected if any member in top-5, else 0), averaged over the 8 QN.
- **Incidental-hit rate**: number of frozen-34 questions that surface ≥1 P-lane row (a P row on a non-note question is an *incidental hit* by construction — there is no note answer there).
- **Wrong-group top-1**: QN count whose rank-1 P row is a row that is present but not of the expected group.
- **Policy-alternative identity**: frozen-global, frozen subject-scoped, and Policy-D all return **identical P-lane rows** for any query — P notes carry no subject, so subject-scoping and lane-separation change only S/W-lane display and citation policy (frozen in 3.6.4), never P retrieval. They therefore collapse to a single P-lane row, labelled **T0** below; their differences live in 3.6.4's S/W/citation comparison and are unchanged here.

## 1. Six-way matrix (P lane)

| Alt | Hit@1 | Hit@3 | Hit@5 | P@5 (correct/slots) | Recall@5 | MRR | Wrong-group top-1 | Incidental (frozen-34) | New P-hits vs T0 |
|---|---|---|---|---|---|---|---|---|---|
| **T0** (frozen global = subject-scoped = Policy-D P-lane) | 5 | 5 | 5 | 21/26 (0.8077) | 0.158 | 0.625 | 1 (QN5) | q20 only (5 rows) | — |
| **T1** alias | 7 | 7 | 7 | 23/28 (0.8214) | 0.408 | 0.875 | 1 (QN5) | q20 only (5 rows) | 0 |
| **T2** suffix stem | 5 | 5 | 5 | 21/26 (0.8077) | 0.158 | 0.625 | 1 (QN5) | q20 only | 0 |
| **T1T2** alias + stem | 7 | 7 | 7 | 23/28 (0.8214) | 0.408 | 0.875 | 1 (QN5) | q20 only | 0 |
| **T1T2G** combo (T1 + T2 + pre-cap group-specificity tie-break) | 7 | 8 | **8** | 23/28 (0.8214) | 0.533 | **0.9375** | 1 (QN6, see note) | q20 (5 rows, 1 new id) | **1** (q20: `e7010fd1`) |
| **C1** min-score gate ≥3.0 | 5 | 5 | 5 | 21/26 (0.8077) | 0.158 | 0.625 | 1 | q20 only | 0 (gate only removes) |
| **C2** informative-overlap gate (≥2 terms, specific ≤3) | 3 | 3 | 3 | 11/11 (1.0000) | 0.150 | 0.375 | 0 | q20 only | 0 |
| **C3** title/tag-match reordering | 5 | 5 | 5 | 21/26 (0.8077) | 0.158 | 0.625 | 1 | q20 only | 0 |
| **C4** tie-break: longer title on score tie | 5 | 5 | 5 | 21/26 (0.8077) | 0.158 | 0.625 | 1 | q20 only | 0 |
| **C5** gate (≥2 terms OR specific OR title/tag) + ordering | 5 | 5 | 5 | 21/26 (0.8077) | 0.158 | 0.625 | 1 | q20 only | 0 |

Per-question detail: `COMPARISON_MATRIX.json → alternatives.*.per_q`.

### Why the numbers look the way they do

- **T2 alone changes nothing** (row ≡ T0): the QN5 `loops`→`loop` stem is the only effect T2 has in this set, but QN5's failure is a *tie*, not a match miss — stem adds no new discriminating signal on the 8 QN. Its value is only *inside* the T1T2G combo (keeps `loop` and `loops` co-matching).
- **T1 is the whole QN1/QN4 fix**: aliases map `javascript→js` and `cross-site scripting→xss`; zero new P-hits anywhere on the 34.
- **QN5 needs pre-cap ordering, not gating**: under T0 the 7 Python-family notes tie at 6.2792; the top-5 cap fills by creation order and drops "Python loops" (`e7010fd1`) — so every C-gate (which can only filter/reorder T0's already-capped rows) leaves QN5 wrong. **No C1–C5 alternative fixes QN5.** Only the pre-cap tie-break in T1T2G (on a score tie, longer/more-specific title first) puts `e7010fd1` at rank 1.
- **T1T2G wrong-group top-1 is QN6, not QN5**: QN6's expected group is "Python" (6 identical notes). The same specificity tie-break that fixes QN5 now ranks the single "Python loops" note (longer title) above the generic "Python" notes on the shared tie, so QN6's rank-1 is the wrong group. QN6 still has 4 correct "Python" slots in top-5 (per-question recall 4/6). The tie-break optimizes specificity, which is right for "which specific loop syntax" (QN5) and slightly wrong for "generic Python" (QN6). This is the known cost of the tie-break and the matrix reports it instead of hiding it.
- **C2 is the only gating that improves precision** (P@5 → 1.0) **by suppressing QN2/QN8** — the two correct 5-row group answers. Net: C2 *reduces* Hit@5 5→3. Gating that removes correct rows to raise the precision ratio is not a win. C1/C3/C4/C5 are identity-on-this-set for the QN metrics (the QN5 miss is pre-retrieval, the q20 set is untouched at this threshold).
- **T1T2G's single new FP is fully characterized**: on q20 (a water-jug academic question), `e7010fd1` "Python loops" enters the P top-5, displacing generic `b2140790` "Python". Both are the *same already-incidentally-surfaced Python family* (all 5 T0 q20 P-rows were Python-family); it is a same-family incidental swap, not a new wrong-subject note. Incidental-hit *question* rate on the frozen 34 is unchanged (q20 only, for every alternative).

## 2. Cross-cutting checks (all alternatives)

| Check | Result |
|---|---|
| **Citation-eligibility violations** | 0 P-lane rows carry doc/page provenance across T0–T1T2G, C1–C5 (P rows must be citation-eligible for *user-note* display only; academic citation requires S/W source+page) |
| **QN3 misleading-note authority** | Every alternative *surfaces* the France "Capital is Lyon" note verbatim, lane-labeled as user note — it is **exposed, not suppressed and not made authoritative**. The lane never corrects or rewrites it. Pass. |
| **Notes distinguishable from academic material** | P rows: `has_doc=false`, no page numbers, lane="P", user-note label. S/W rows: `has_doc=true`, doc+page. No P row masquerades as academic. Pass. |
| **Frozen-34 S-lane regression** | Guardrail in runner: fresh S-lane run == frozen 3.6.4 B row-for-row on all 34 (`s_lane_matches_frozen_B_row_for_row: true`). All alternatives are P-lane-only; S-lane subject evidence is unchanged. Pass. |
| **Index integrity** | SHA256 before == after on every run (`048baf59…`); `read_only: true`. No notes modified. Pass. |

## 3. Best-justified combination

**T1T2G** (T1 alias + T2 suffix co-match + pre-cap group-specificity tie-break):
only configuration with Hit@5 = 8/8, MRR 0.9375, Recall@5 0.533.
Cost: **1 new P-hit id on the frozen 34** (q20 `e7010fd1`, same-family swap) and **QN6 top-1 wrong-group** (tie-break side effect; 4/6 slots still correct).

**Minimum-justified combination** (what 3.6.6 should actually ship): **T1 alone** — fixes the two reproduced tokenizer failures (QN1/QN4) with **zero** new P-hits, zero gating, zero reordering; leaves QN5/q20 behavior exactly as the frozen baseline documents it. T1T2G is the fuller fix; its q20 incidental swap and QN6 top-1 cost must be accepted knowingly before adopting it.

## 4. No-subject set (D1–D6, separate from frozen baseline)

Expected behavior defined *before* running (see `NO_SUBJECT_ROUTING_RESULTS.json → no_subject_set`). Actual (P/S lane counts; W-lane discovery = rows beyond top-K, not scored separately):

| Q | Type | Expected | Actual (P / S) | P-side verdict | S-side verdict |
|---|---|---|---|---|---|
| D1 | answerable-from-note | XSS note hit | 1 / 3 | **correct** (XSS rank 1, no doc → note display) | 3 S rows, discovery-only |
| D2 | no-matching-note | P=0 | 0 / 2 | **correct abstention on P** | 2 weak S rows (databases/trees) |
| D3 | multi-group match | Python + Python loops, group identity kept | 5 / 2 | **partial**: 5 generic "Python" rows, "Python loops" group absent from top-5 (T0 cap; T1T2G would surface it) | 2 S rows |
| D4 | wider-corpus-only | P=0, S=0, W discovery only, unverified | 0 / 4 | P correct | **limitation**: S surfaces 4 off-scope rows (PEAS ∉ S subject) |
| D5 | should-abstain | P=0, S=0, no discovery, clean abstention | 0 / 4 | P correct | **limitation**: 4 weak S rows on "water/point" — a no-subject clean abstention is achievable on P only; S lane has no subject gate to abstain on |
| D6 | accidentally-unrelated | P=0, S weak-or-absent, W discovery | 0 / 3 | P correct | 3 rows (knowledge/frames) — matches "weak" |

**Abstention correctness: P lane 6/6; S lane cannot cleanly abstain without a subject scope** — recorded limitation, not a P-lane failure. No-subject queries never silently assume a subject in the P lane: P rows are returned only when a P note actually matches (D2/D4/D5/D6 all P=0).

## 5. Verdict inputs for 3.6.5-F

- Failures reproduced (A): QN1/QN4 empty, QN5 wrong-group top-1, q20 5 incidental P-rows — all row-for-row as frozen 3.6.4.
- Small deterministic correction evidenced: **T1, 2 alias entries, 0 FPs, 0 gating** — the minimal fix.
- QN1/QN4 improved without unacceptable FPs: yes (T1; T1T2G costs 1 characterized same-family swap).
- QN5/q20 improved without suppressing legit notes: QN5 fixed only by T1T2G's tie-break (suppresses nothing — reorders the tie); q20's 5 rows are *unavoidable* on P (a P note genuinely shares the term `use`/`loops`); no alternative removes q20 P-rows except C2, which also kills QN2/QN8 (reject).
- QN3 not authoritative: pass on every alternative.
- No-subject tested and safe on P: 6/6; S-lane abstention limitation recorded.
- Frozen 34 unchanged (guardrail + echo): pass.
- No subject/citation regression: pass.
