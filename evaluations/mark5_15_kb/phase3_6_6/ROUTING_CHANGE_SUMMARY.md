# Phase 3.6.6 — Routing Change Summary

Production diff: **`src/study_assistant.py` only** — +98 / −4 lines, one file. No
router changes, no new index, no schema migration, no frontend change.
(Reproduce: `git diff HEAD -- src/study_assistant.py`.)

## Behavior spec

Lanes (from 3.6.4, frozen): **P** = user notes (no `doc` object), **S** = chunks of the
4 verified-clean CT601-N docs (`doc-9de2…/fd9b…/a1ad…/e141…` = src 046/047/052/057),
**W** = the other 4,677 wider-corpus chunks.

### (A) Subject selected (`POST /api/chat` with `subject: "<str>"`)

- Answer = S top-1, else P top-1. **W never answers** — it is discovery-only with
  `w_citations_allowed: false`. No silent broadening: with S empty and P empty, the
  route abstains even though W rows may exist.
- P remains a **separate visible group** (its rows and titles are surfaced, labeled
  "Personal notes", `citation_eligible: false` — a misleading note like France
  "Capital is Lyon" is surfaced verbatim as the user's record, never corrected).
- S group: `citation_eligible: true`, `discovery_only: false`. Citations/provenance
  (doc_id, filename, page_start/end, sha256, excerpt) are attached **only** to rows
  that carry a real `doc` object; nothing is invented.
- W group: `citation_eligible: false, discovery_only: true, w_citations_allowed: false`.

### (B) No subject (`subject` absent / null / empty / whitespace)

- **Never assume a subject.** Answer = P top-1 only. With no matching personal note,
  clean abstention: the router's "I do not know" is preserved, `note_id`/`doc` null.
- Multi-group matches preserve **group identity**: `groups.P.rows` keeps each row's
  original `title` (e.g. D3 "Which of my notes use for loops?" → both "Python" and
  "Python loops" rows remain distinct).
- W stays discovery-only; S rows surface as `discovery_only: true` evidence but are
  not authoritative for the answer.

### (C) Citation rules (all modes)

- Academic citations require valid source **and** page provenance — only S rows have it.
- Personal notes are labeled as such (`groups.P.citation_eligible: false`); their
  content is returned verbatim, including factually-wrong notes (QN3).
- W is never authoritative and never citable.
- No invented note ids, doc ids, titles, or pages: `doc` is copied from the retrieval
  row, `excerpt` is truncated from `content` (≤ 500 chars), `note_id` is the row's `id`.

### (D) Query-side alias expansion (T1, the only retrieval change)

- `QUERY_ALIASES = {"javascript": ("js",), "cross-site scripting": ("xss",)}` — the two
  phrases that 3.6.5 proved miss tokenization. Applied at the top of `NoteStore.search`
  by appending the alias terms to the tokenized query list before TF-IDF scoring.
- Deterministic phrase check on `query.lower()`; no fuzzy matching, no stemming, no
  ranking-model change. No-op on any query that doesn't contain the phrase.
- Measured 3.6.5: 0 new P-hits on the frozen 34-question baseline; fixes QN1 & QN4.

### API surface

| Endpoint | Change |
|---|---|
| `POST /api/chat` | New optional body field `subject` (string or null). Non-string non-null → `400 VALIDATION_ERROR`. Empty/whitespace string → no-subject mode. |
| response body | Additive `groups` field (P/S/W groups with rows + flags). `null` on arithmetic/unknown/knowledge routes (only generation-route consults notes). All pre-existing keys unchanged. |
| `POST /api/notes/search` | Inherits T1 alias expansion (it calls the same `NoteStore.search`). |

### What did NOT change

- Router path priority (Arithmetic → Unknown → Knowledge → Generation) and KB loading.
- TF-IDF scoring, per-doc cap (≤ 2 chunks/doc in top-5), stopword sets, substring
  fallback, note create/update/delete endpoints, rate limiting.
- Frozen artifacts: `phase3_6_3/RAW_MODE_RESULTS.json`, `QUESTION_SET.json`,
  `SUPPLEMENTARY_NOTE_QUESTIONS.json`, the 34-question baseline, all original notes
  (index SHA256 asserted unchanged).
- Frontend: single `/api/chat` caller; additive fields are non-breaking.

## Test coverage (new file `tests/test_mark5_15_scope_routing.py`, 40 tests, 15 required categories)

1. T1 aliases hit the right notes without false positives on clean queries.
2. Lane classification P/S/W incl. doc-without-doc_id → W.
3. Subject selection: S-primary answer, P fallback, W never answers, W-discovery flags.
4. Evidence ranking: S rows sorted by score; per-doc cap survives lane split (3 W → 2 rows).
5. P/S separation: P rows carry no `doc`, `citation_eligible: false`.
6. W citation exclusion: `w_citations_allowed: false`; W-only query abstains.
7. No-subject variants D1–D5 (P-answerable, P-absent abstention, group identity,
   wider-only, clean abstention).
8. Abstention: S-only query with no subject does not silently broaden; open question → "I do not know".
9. QN regressions: QN1/QN4 now hit; QN5 limitation pinned; q20 P-answer; QN3 verbatim
   misleading note; KB still beats notes ("Paris" over "Capital is Lyon").
10. Citation provenance: S answer carries full doc provenance; P answer has `doc: None`;
    arithmetic route has `groups: null`.
11. API/UI compatibility: exact response key set; `/api/notes/search` results;
    direct `_reproduce_chat` calls.
12–15. (Covered within the above: HTTP 400 on `subject: 7`; seeded-store server tests;
    group-identity preservation under multi-group P matches.)
