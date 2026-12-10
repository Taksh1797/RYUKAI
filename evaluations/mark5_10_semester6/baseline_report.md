# Mark 5.10 — Semester VI Retrieval Baseline Report

Corpus: 74 synthetic notes, 122 queries, top-K = 5. Unmodified `NoteStore.search` (router-free, deterministic; index order is the only tie-break).

## Definitions
- **p5_mean**: mean over queries of |top5 ∩ relevant| / 5
- **r5_mean**: mean over queries of |top5 ∩ relevant| / |relevant| (0 if none relevant)
- **hit5_mean**: fraction of answerable queries with ≥1 relevant in top5
- **mrr_mean**: mean over answerable queries of 1/rank of first relevant (0 if none)
- **unanswerable_fp_rate**: fraction of unanswerable queries returning ≥1 result
- **answerable_no_result_rate**: fraction of answerable queries returning 0 results
- **cross_subject_confusion_rate**: fraction of answerable queries with ≥1 result whose top-1 result's subject != query subject

## Per subject (macro rows)
| subject | queries | P@5 | R@5 | Hit@5 | MRR | unans-FP | ans-no-result | x-subject |
|---|---|---|---|---|---|---|---|---|
| ct601 (CT601-N Artificial Intelligence) | 22 | 0.1545 | 0.7727 | 1.0000 | 0.9706 | 0.6000 | 0.0000 | 0.0000 |
| ce602 (CE602-N Python Programming) | 20 | 0.1600 | 0.7500 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| ce603 (CE603-N Cryptography & Network Security) | 21 | 0.1619 | 0.7619 | 1.0000 | 1.0000 | 0.8000 | 0.0000 | 0.0000 |
| ct604 (CT604E-N Machine Learning) | 19 | 0.1895 | 0.8421 | 1.0000 | 0.9375 | 1.0000 | 0.0000 | 0.0000 |
| ct605a (CT605A-N Soft Computing) | 18 | 0.1778 | 0.8889 | 1.0000 | 0.9688 | 1.0000 | 0.0000 | 0.0000 |
| ct606 (CT606-N Project I) | 11 | 0.1636 | 0.8182 | 1.0000 | 0.9444 | 0.5000 | 0.0000 | 0.0000 |
| ct607 (CT607-N Seminar) | 11 | 0.1636 | 0.7273 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |

## Five theory subjects (micro)
queries=100 (answerable 80, unanswerable 20)
P@5=0.1680  R@5=0.8000  Hit@5=1.0000  MRR=0.9750
unanswerable-FP=0.8500  answerable-no-result=0.0000  cross-subject-confusion=0.0000

## Overall (micro, all 7 subjects)
queries=122 (answerable 97, unanswerable 25)
P@5=0.1672  R@5=0.7951  Hit@5=1.0000  MRR=0.9742
unanswerable-FP=0.8400  answerable-no-result=0.0000  cross-subject-confusion=0.0000

## Per style
| style | queries | P@5 | R@5 | Hit@5 | MRR |
|---|---|---|---|---|---|
| answer-absent | 20 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| comparison | 8 | 0.2750 | 1.0000 | 1.0000 | 1.0000 |
| definition | 11 | 0.2000 | 1.0000 | 1.0000 | 1.0000 |
| direct | 30 | 0.2000 | 1.0000 | 1.0000 | 1.0000 |
| insufficient-context | 5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| long-descriptive | 3 | 0.2000 | 1.0000 | 1.0000 | 0.6667 |
| paraphrase | 11 | 0.2000 | 1.0000 | 1.0000 | 1.0000 |
| practical | 2 | 0.2000 | 1.0000 | 1.0000 | 1.0000 |
| procedure | 13 | 0.2000 | 1.0000 | 1.0000 | 1.0000 |
| short-keyword | 4 | 0.2000 | 1.0000 | 1.0000 | 1.0000 |
| similar-terminology-across-subjects | 15 | 0.2267 | 1.0000 | 1.0000 | 0.9000 |

## Cross-subject top-1 flow (query subject -> top-1 note subject)
```
(none)
```

## Notable failures (answerable, no relevant in top5)
(none — every answerable query has a relevant note in its top5)