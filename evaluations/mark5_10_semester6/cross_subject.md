# Mark 5.10 Phase 3 — Cross-Subject Confusion Test (write-up)

Data source: `corpus.json` (query subject + note subject fields) and
`baseline_results.json` (`reports.cross_subject_pairs`,
`reports.by_subject[*].cross_subject_confusion_rate`), produced by the
unmodified `NoteStore.search` via `run_eval.py`.

## What was tested

- Every corpus query carries an explicit `subject`; every synthetic note
  carries an explicit `subject`. The runner (runner-only bookkeeping; the
  app itself has no subject field) records the subject of each query's
  top-1 retrieved note.
- No subject-filtering feature exists in the application, and none was
  added for this benchmark (hard constraint: "do not introduce a
  subject-filtering feature solely for benchmarking"). The test measures
  whether keyword TF-IDF-lite ranking alone keeps results inside the
  query's subject when shared vocabulary could pull them out.
- Denominator: answerable queries with ≥1 retrieved result (122 queries;
  97 answerable, all 97 returned ≥1 result).

## Result

- **Cross-subject top-1 confusion rate: 0.0** on every subject row, on
  the five-theory combined row, and on the overall micro row.
- `reports.cross_subject_pairs` is empty: no answerable query's top-1
  result belongs to a different subject. Top-1 stays in-subject in 100%
  of the 97 answerable queries.
- Per-subject counts (n_queries, xsub_conf): ct601 22/0.0, ce602
  20/0.0, ce603 21/0.0, ct604 19/0.0, ct605a 18/0.0, ct606 11/0.0,
  ct607 11/0.0.

## Interpretation

- The synthetic notes use distinct jargon per subject (e.g. "perceptron"
  vs "SHA-256" vs "fuzzy membership"), so the dominant topic words in
  each query match their own subject's notes with strictly higher
  TF-IDF scores than any cross-subject overlap. Overlap terms ("system",
  "model", "project", "presentation") are shared but low-IDF enough not
  to flip top-1.
- Note the weaker guarantee this gives: positions 2–5 are **not**
  checked for subject purity (the metric is top-1 only), and the 21
  unanswerable false positives do return cross-subject-looking notes —
  but that is measured under `unanswerable_fp_rate` (0.84), not under
  the cross-subject metric, since unanswerable queries have no subject
  expectation.

## Not skipped

- No per-subject filtering, no subject weights, no retrieval-code
  change. The test is pure measurement on the shipped path.
