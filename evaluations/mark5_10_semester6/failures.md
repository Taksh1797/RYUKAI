# Mark 5.10 Phase 5 — Failure Analysis

Source: `baseline_results.json` (unmodified `NoteStore.search`). Denominators
stated per metric; no metric is averaged over a hidden set.

## Corpus shape

- 122 queries: **97 answerable, 25 unanswerable** (per-subject: ct601 22,
  ce602 20, ce603 21, ct604 19, ct605a 18, ct606 11, ct607 11).
- Hit@5 = 1.0 on all 97 answerable; answerable no-result rate = 0.0.
- R@5 overall = 0.7951 is a denominator effect: r5 = 0 for every
  unanswerable query (empty relevance set) and 1.0 for every answerable
  one — (97·1 + 25·0)/122 = 0.795. **No answerable query has a partial
  top-5 miss.**
- MRR = 0.9742 comes entirely from 5 queries whose relevant note lands
  at rank 2 (rr = 0.5 each): (92·1 + 5·0.5)/97 = 0.974.

## Failure records

### A. Ranking (relevant note present, not top-1) — 5 records

| id | subject | text | expected | retrieved top5 | 1st-rel rank | category |
|----|---------|------|----------|----------------|--------------|----------|
| q-004 | ct601 | "…Manhattan distance… which informed search algorithm… heuristic safe?" | ct601-04 | ct601-03, ct601-04, ct601-02, ct601-12, ce602-02 | 2 | near-duplicate topic: top-1 is a sibling informed-search note that shares "heuristic"/"search"; the expected note is rank 2 |
| q-065 | ct604 | "Clustering similar data into groups" | ct604-04 | ct604-01, ct604-04, ce603-03, ce602-11, ce602-01 | 2 | synonym/dilution: "clustering" matches the general ML-intro note (ct604-01) at least as strongly as the k-means note |
| q-082 | ct605a | "Explain soft computing integration of fuzzy, neural and evolutionary" | ct605a-12 | ct605a-10, ct605a-12, ct605a-11, ct605a-05, ct604-08 | 2 | three-way topic overlap: fuzzy / neural / evolutionary each have their own note; the "integration" note loses to the fuzzy note on shared terms |
| q-102 | ct606 | "How do I document the design of a project?" | ct606-04 | ct606-02, ct606-04, ct606-01, ct606-07, ct606-05 | 2 | generic "project" tokens hit the SRS/planning note (ct606-02) before the design-documentation note |
| q-117 | ct604 | "Explain the backpropagation formula for a deep network" | ct604-09 | ct604-08, ct604-09, ct601-11, ct605a-05, ct605a-10 | 2 | "deep network"/"neural" tokens tie the intro MLP note (ct604-08) ahead of the backprop note |

All 5: in-subject, relevant note **inside top-5**, cross-subject
confusion = 0. Impact: top-1 answer attribution points at a sibling
note; the correct note is still shown at rank 2.

### B. Unanswerable false positives — 21 of 25 returned ≥1 result
(`unanswerable_fp_rate` = 21/25 = 0.84)

| id | subject | text | count | top-1 | category |
|----|---------|------|-------|-------|----------|
| q-017 | ct601 | "Explain quantum error correction in artificial intelligence" | 4 | ce602-09 | insufficient info (no QEC notes) + shared token "error" |
| q-018 | ct601 | "What is the current world record in chess?" | 3 | ct601-08 | out-of-domain fact; tokens "record"/"game" match a match-play note |
| q-033 | ce602 | "How do I compile and run Rust code?" | 4 | ce602-09 | language-adjacent: "compile"/"run"/"code" hit C-style notes |
| q-034 | ce602 | "Can you tell me more about that?" | 4 | ct601-01 | vague follow-up (stopword-ish); residual token matches |
| q-049 | ce603 | "How do I pick a lottery number that will win?" | 5 | ct606-04 | out-of-domain; "number" matches notes |
| q-050 | ce603 | "Explain a zero-knowledge proof in detail" | 2 | ct601-08 | insufficient info (no ZK notes); "proof" matches |
| q-066 | ct604 | "How do I tune a hyperparameter in a random forest?" | 5 | ct604-11 | insufficient info (no random-forest note); "hyperparameter" matches |
| q-067 | ct604 | "Explain reinforcement learning in depth" | 5 | ct601-02 | insufficient info (no RL notes); "learning" is broad |
| q-083 | ct605a | "How do I implement a genetic algorithm in Java?" | 5 | ct601-12 | adjacent (GA notes exist, "in Java" makes it unanswerable as marked); "algorithm" matches |
| q-092 | ct606 | "How do I deploy a project to the cloud?" | 5 | ct606-04 | out-of-domain (no cloud notes); "deploy"/"project" match |
| q-103 | ct607 | "How do I win a seminar prize?" | 4 | ct607-01 | out-of-domain; "seminar" matches |
| q-104 | ct607 | "Explain peer review of a journal paper" | 5 | ct607-03 | insufficient info (no peer-review note); "review" matches |
| q-105 | ct601 | "What was the result again?" | 3 | ct606-03 | vague follow-up; "result" matches |
| q-106 | ce602 | "Tell me more." | 3 | ct601-01 | vague follow-up |
| q-107 | ce603 | "Is that right?" | 2 | ct601-04 | vague follow-up |
| q-108 | ct604 | "What do you mean?" | 2 | ct605a-04 | vague follow-up; "mean" matches a statistics note |
| q-111 | ce602 | "Explain Go language concurrency" | 2 | ce603-01 | language-adjacent; "concurrency" matches a networking note |
| q-112 | ce602 | "How do I install a Windows kernel driver?" | 1 | ct604-07 | out-of-domain |
| q-114 | ce603 | "Explain the ENIGMA rotor machine" | 5 | ct601-01 | insufficient info (history, not in corpus); "cipher"/"machine" match |
| q-115 | ct605a | "How do I build an ant colony optimization algorithm?" | 5 | ct605a-09 | adjacent (ACO not in corpus); "optimization"/"algorithm" match |
| q-116 | ct607 | "How do I write a grant proposal?" | 1 | ce602-08 | out-of-domain |

Breakdown: **16 insufficient-info / out-of-domain** (no corpus note can
be the right answer — unfixable by retrieval without inventing
content) and **5 vague conversational follow-ups**
(q-034, q-105–q-108 — a router-level concern: these are exactly what the
router's Unknown stage is for; retrieval is only consulted when the
router passes a question through, so the user-facing path may never
reach notes for these; verify empirically in Phase 7).

Root cause for all 21: `RETRIEVAL_THRESHOLD = 0.1` is a near no-op at
N = 74 (AUDIT.md §7/§4) — any single content-word hit scores ≥ ~1.0, so
the threshold rejects almost nothing, and the substring fallback has no
threshold at all.

### C. Cross-subject — 0 failures

Top-1 subject confusion = 0.0 on every row; `cross_subject_pairs` is
empty. No records.

### D. Not present

- No answerable no-result cases (0.0).
- No answerable partial top-5 misses (every answerable query has full
  relevant coverage in top-5; losses are rank-2 only, section A).
- No router-priority failures measurable in this router-free baseline
  (deferred to Phase 7).

## Selected high-impact problems (≤3)

1. **Unanswerable FP rate 0.84 (threshold near no-op).** Highest impact,
   but **16/21 are caused by missing source info** — the spec forbids
   "fixing" those via retrieval (a threshold that rejects them would
   also start rejecting thin but legitimate real-user queries; see
   Phase 6 decision). The 5 vague ones are router-stage, not
   retrieval-stage.
2. **5 rank-2 near-miss pairs** (sibling notes in dense topic
   clusters). Relevant note is always in top-5; fixing requires
   fine-grained term weighting or embeddings — both out of scope
   ("no embeddings"; do not optimize for the synthetic set).
3. **None** — cross-subject and no-result rates are 0.0.

Decision recorded in `improvements.md` (Phase 6): **validation-only
milestone; no retrieval-code change**, with the evidence above.
