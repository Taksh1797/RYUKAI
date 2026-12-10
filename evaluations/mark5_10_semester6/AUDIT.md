# Mark 5.10 Phase 1 — Architecture Audit (read-only)

No application code was changed in this audit. Everything below is observed
behavior of the shipped Mark 5.8/5.9 code.

## 1. Retrieval path (the 9 steps, as implemented)

1. **Request validation** — `StudyAssistantHandler._handle_chat`
   (`src/study_assistant.py`): rate limit (30/60 s per IP, chat only) → JSON
   body ≤ 10 KB → `question` is a non-empty string, ≤ 500 chars.
   `GET /api/notes/search` caps the query at 100 chars.
2. **Normalization** — `question.strip()`; the router separately normalizes
   for KB matching via `re.sub(r"\s+", " ", q.strip().lower())`.
3. **Router interaction first** — `Router.route(question)` runs in strict
   priority order: Arithmetic regex → Unknown patterns (17 regexes) →
   Knowledge Base (98-entry `data/qa_5_5/qa_5_5_train.json`, exact then
   **bidirectional** substring: `key in norm_q or norm_q in key`) →
   Generation (always the literal `"I do not know"`; the GPT is never run).
4. **Note search only on Generation** — notes are consulted only when the
   question survived arithmetic, unknown-patterns and the KB.
5. **Tokenization** — `NoteStore._tokenize`: `re.findall(r'\w+', text.lower())`,
   drop `STOPWORDS` (~50 words) and 1-char tokens. No stemming: "method"
   never matches "methods", "fuzzy" matches only "fuzzy".
6. **TF-IDF-lite scoring** — `_search_tfidf`: for each query term,
   `idf = (N/df)**0.5` (N = note count, df = notes containing the term in
   title+content+tags); note score = Σ tf·idf over query terms.
7. **Relevance threshold** — keep notes with score ≥ `RETRIEVAL_THRESHOLD`
   (0.1). Observed: any single content-word hit gives score ≥ ~1.0 for
   N=72, so the threshold rejects almost nothing in this corpus; it is a
   near-no-op, not a real filter.
8. **Ranking + top-K** — stable sort by score descending, truncated to
   `RETRIEVAL_TOP_K` = 5. Ties keep index (creation) order.
   Fallback: if **all** query tokens are stopwords/1-char, `_search_substring`
   (case-insensitive substring count, ≥ 2 chars, no threshold, top-5 stable).
9. **Attribution** — top result becomes the answer: `source = "Study Notes"`,
   `route = "study_notes"`, `note_id` included. KB hits are attributed
   "Knowledge Base"; arithmetic "Calculator"; everything else "Unknown".
   **Caveat (pre-existing):** KB hits are answered with a Mark 5.5 generic
   fact without checking notes — e.g. a Semester VI question containing the
   KB key "what keyword starts a function in python?" is answered "def" from
   the knowledge base, not from Python notes.

## 2. Independent (router-free) invocation

```python
from pathlib import Path
from src.study_assistant import NoteStore, RETRIEVAL_TOP_K, RETRIEVAL_THRESHOLD
store = NoteStore(Path(tmp_dir))      # reads seeded index.json; no Router
results = store.search(query)          # ≤5 results, threshold 0.1, deterministic
```

- `NoteStore.__init__` creates the directory and loads `index.json`;
  `_search_tfidf` loads every note file via `get()`.
- For stable-ID evaluation corpora, seed `<id>.json` note files plus
  `index.json` directly into a temp dir. `NoteStore.create()` mints
  `uuid4` IDs and wall-clock timestamps, so it is not usable for a
  deterministic corpus.
- `search()` is fully deterministic: no randomness, no time, no model.
  Note order in `index.json` is the only tie-break (stable sort).

## 3. KB interception risk for Semester VI queries (Phase 7 planning)

The 98 KB keys include short generic phrases that intercept subject queries
via bidirectional substring matching. Predicted intercepts (to be verified
empirically in Phase 7, not assumed):
- "what keyword starts a function in python?" → `def`
- "what does get do in http?" / "what does api stand for?" style keys
- bare short keys: "count to 5.", "list three animals.", "hi, how are you?"
  — any query containing one of these full keys, or *being* a substring of
  a key (e.g. query "list" ⊂ "list the first five even numbers." → answers
  "2 4 6 8 10"), is answered from the KB, never reaching notes.

## 4. Other observed properties

- Binding is hardcoded `127.0.0.1`; static serving is MIME-whitelisted and
  traversal-guarded. None of this affects retrieval quality.
- Search recomputes IDF every call (fine at N=72; would matter at 1000+).
- The substring fallback has **no** threshold — any ≥2-char query whose
  tokens are all stopwords can return 5 results regardless of relevance.
- `index.json` is optional for reads: `get()` works on files alone; the
  search path iterates the index, so the eval corpus must seed both.
