# RYUKAI Mark 5.8 — Study Assistant MVP Architecture Design

**Status:** Design phase — not implemented  
**Based on:** Mark 5.7.1 router (99% benchmark accuracy)  
**Approach:** Minimal HTTP server + vanilla HTML/JS (Approach 1)  
**Constraints:** No new deps, 127.0.0.1 only, deterministic, KISS/YAGNI/DRY

---

## 1. Existing Architecture & Reusable Components

### 1.1 Router (`src/router.py`)
- **Four paths** in priority order: `Arithmetic` → `Unknown` → `Knowledge` → `Generation`
- **RouteType enum**: `ARITHMETIC`, `KNOWLEDGE`, `GENERATION`, `UNKNOWN`
- **Entry point**: `Router(device="cpu").route(question: str) -> Tuple[RouteType, str]`
- **Arithmetic**: Regex pattern `_ARITH_PATTERN` + `_OP_MAP` (generalizes to unseen operands)
- **Knowledge**: Case-insensitive substring containment from `data/qa_5_5/qa_5_5_train.json` (98 entries)
- **Unknown**: Pattern-based detection (`_UNKNOWN_PATTERNS`) for personal/future/riddle questions
- **Generation**: Honest `"I do not know"` — no model call (fixed in Mark 5.7)

### 1.2 Knowledge Base
- **File**: `data/qa_5_5/qa_5_5_train.json` — 98 QA pairs across arithmetic, facts, science, programming, instruction, conversation, unknown
- **Load**: `load_knowledge_base()` returns `Dict[normalized_question, answer]`
- **Match**: Exact → partial substring (`key in query or query in key`)

### 1.3 Tests & Benchmark
- **Router tests**: `tests/test_mark5_7_router.py` — 28 tests, all passing
- **Benchmark**: `evaluations/mark5_7_benchmark/` — 100 cases, 99% accuracy, independent runner

### 1.4 Project Structure
```
D:\RYUKAI\
├── src/
│   ├── __init__.py
│   ├── router.py           ← REUSE
│   ├── model.py
│   ├── tokenizer.py
│   └── dataset.py
├── data/
│   └── qa_5_5/
│       └── qa_5_5_train.json   ← REUSE as KB
├── tests/
│   └── test_mark5_7_router.py  ← EXTEND for study notes
├── evaluations/
│   └── mark5_7_benchmark/      ← PRESERVE
└── scripts/                    ← UNCHANGED
```

---

## 2. Proposed Frontend/Backend Structure

### 2.1 New Files (Mark 5.8)
```
D:\RYUKAI\
├── src/
│   └── study_assistant.py    ← NEW: HTTP server + API + note store + retrieval
├── web/
│   ├── index.html            ← NEW: Single-page chat UI
│   ├── app.js                ← NEW: Frontend logic (fetch, render, source badges)
│   └── style.css             ← NEW: Minimal styling
├── tests/
│   └── test_mark5_8_study.py ← NEW: Study assistant tests
└── MARK_5_8_DESIGN.md        ← THIS FILE
```

### 2.2 Runtime Directories
- **Notes storage**: `~/.ryukai/notes/` (env `RYUKAI_NOTES_DIR` override)
  - One JSON file per note: `<uuid>.json`
  - Index file: `index.json` (optional, for faster listing)

---

## 3. Single Stdlib HTTP Server Design

### 3.1 Server Implementation (`src/study_assistant.py`)
- **Base**: `http.server.ThreadingHTTPServer` (Python 3.7+)
- **Bind**: `127.0.0.1` only (hardcoded, not configurable)
- **Port**: Default `8765`, configurable via `--port` CLI arg
- **Routes**: Exact path matching, no regex routing lib
- **Request parsing**: `urllib.parse`, `json` stdlib only
- **Response**: JSON with `Content-Type: application/json`

### 3.2 Server Class Structure
```python
class StudyAssistantHandler(BaseHTTPRequestHandler):
    # GET  /                    -> serve web/index.html
    # GET  /web/*               -> serve static files (app.js, style.css)
    # POST /api/chat            -> route question, return {route, answer, source}
    # POST /api/notes           -> create note, return {id, title, created}
    # GET  /api/notes           -> list all notes (metadata only)
    # GET  /api/notes/search?q= -> search notes, return top-K with scores
```

### 3.3 Static File Serving
- Serve `web/index.html` at `/`
- Serve `web/app.js`, `web/style.css` under `/web/`
- MIME types: `.html` → `text/html`, `.js` → `application/javascript`, `.css` → `text/css`
- Path traversal protection: `pathlib.Path.resolve()` + prefix check

---

## 4. API Contracts

### 4.1 GET /
**Response:** `200 OK`, `text/html` — serves `web/index.html`

### 4.2 POST /api/chat
**Request:**
```json
{ "question": "string (1-500 chars)" }
```

**Response:** `200 OK`
```json
{
  "route": "arithmetic|knowledge|generation|unknown|study_notes",
  "answer": "string",
  "source": "Calculator|Knowledge Base|Study Notes|Unknown",
  "note_id": "uuid|null"  // only for study_notes route
}
```

**Errors:**
- `400`: Missing/invalid `question`, length > 500
- `500`: Internal error (logged, not exposed)

### 4.3 POST /api/notes
**Request:**
```json
{
  "title": "string (1-100 chars)",
  "content": "string (1-5000 chars)",
  "tags": ["string", ...]  // optional, max 10 tags, each 1-30 chars
}
```

**Response:** `201 Created`
```json
{
  "id": "uuid",
  "title": "string",
  "content": "string",
  "tags": ["string", ...],
  "created": "ISO8601 UTC",
  "source": "user"
}
```

**Errors:**
- `400`: Validation failure (missing fields, length, tag limits)
- `500`: Storage write failure

### 4.4 GET /api/notes
**Response:** `200 OK`
```json
{
  "notes": [
    { "id": "uuid", "title": "str", "tags": ["str"], "created": "ISO8601" },
    ...
  ],
  "total": 42
}
```

### 4.5 GET /api/notes/search?q=
**Query:** `q=search+terms` (required, 1-100 chars, URL-encoded)
**Response:** `200 OK`
```json
{
  "results": [
    {
      "id": "uuid",
      "title": "str",
      "content": "str",
      "tags": ["str"],
      "created": "ISO8601",
      "score": 0.87,
      "matched_terms": ["term1", "term2"]
    },
    ...
  ],
  "query": "search terms",
  "total": 3
}
```
- **Top-K**: 5 (hardcoded)
- **Threshold**: Score ≥ 0.1 (configurable constant)

---

## 5. Router Integration & Source-Label Mapping

### 5.1 Route Priority (Extended)
```
1. Arithmetic      → source: "Calculator"
2. Unknown         → source: "Unknown"
3. Knowledge Base  → source: "Knowledge Base"
4. Study Notes     → source: "Study Notes"  (NEW: searched after KB)
5. Generation      → source: "Unknown"      (honest "I do not know")
```

### 5.2 Study Notes Search Integration
- **When**: After KB match fails, before Generation
- **How**: Call retrieval algorithm on note contents + titles + tags
- **Threshold**: Only return note match if score ≥ 0.1
- **Attribution**: Include `note_id` in response for traceability

### 5.3 Source Label Mapping (UI Badges)
| RouteType | Source Label | UI Badge Class |
|-----------|-------------|----------------|
| ARITHMETIC | "Calculator" | `.badge-calculator` |
| KNOWLEDGE | "Knowledge Base" | `.badge-kb` |
| STUDY_NOTES* | "Study Notes" | `.badge-notes` |
| UNKNOWN | "Unknown" | `.badge-unknown` |
| GENERATION | "Unknown" | `.badge-unknown` |

*NEW: Internal route type for study notes match

---

## 6. Study-Note JSON Schema & Storage Lifecycle

### 6.1 Note File Schema (`<uuid>.json`)
```json
{
  "id": "uuid4-string",
  "title": "string",
  "content": "string",
  "tags": ["string", ...],
  "created": "2026-12-06T12:34:56.789Z",
  "source": "user"
}
```

### 6.2 Storage Operations
- **Create**: Generate UUIDv4, write atomic (temp file + rename), update index
- **Read**: Load single note by ID
- **List**: Read index.json or scan directory (fallback)
- **Search**: Load all notes, score in memory (dataset is small — <1000 notes expected)
- **Persistence**: Survives server restart, no database needed

### 6.3 Notes Directory Structure
```
~/.ryukai/notes/
├── index.json          ← optional: [{"id": "...", "title": "...", "tags": [...], "created": "..."}, ...]
├── a1b2c3d4-....json
├── e5f6g7h8-....json
└── ...
```

---

## 7. Deterministic Retrieval Algorithm

### 7.1 Algorithm: Keyword Overlap Scoring (TF-IDF-lite)
**Goal:** Deterministic, no ML deps, fast for <1000 notes

```
For each note:
  1. Tokenize query: lowercase, split on non-alphanumeric, filter stopwords
  2. Tokenize note: title + content + tags (joined)
  3. Compute term frequency (TF) for query terms in note
  4. Compute IDF: log(N / df) where N=total notes, df=docs containing term
  5. Score = sum(TF * IDF) for each query term
  6. Normalize: score / sqrt(sum(TF^2) * sum(IDF^2))  → cosine similarity
```

### 7.2 Implementation Details
- **Stopwords**: Hardcoded set (~50 common English words)
- **Tokenization**: `re.findall(r'\w+', text.lower())`
- **IDF cache**: Recomputed on each search (small N, negligible cost)
- **Top-K**: 5 results, sorted by score descending
- **Threshold**: Return only results with score ≥ 0.1

### 7.3 Why Not Full TF-IDF / Embeddings?
- **YAGNI**: Notes dataset is small, keyword overlap suffices
- **Deterministic**: No random seeds, no model weights
- **Auditable**: Score breakdown can be logged/inspected
- **Zero deps**: Pure stdlib

---

## 8. Error Handling & API Response Formats

### 8.1 Error Response Schema
```json
{
  "error": {
    "code": "VALIDATION_ERROR|NOT_FOUND|INTERNAL_ERROR",
    "message": "Human-readable description",
    "details": {}  // optional, e.g., field-specific errors
  }
}
```

### 8.2 HTTP Status Codes
| Code | When |
|------|------|
| 200 | Success (GET, POST /api/chat) |
| 201 | Created (POST /api/notes) |
| 400 | Bad request (validation, missing fields, length) |
| 404 | Note not found (if GET /api/notes/<id> added later) |
| 500 | Internal server error (logged, never expose stack) |

### 8.3 Input Limits (Security)
| Field | Limit |
|-------|-------|
| Question (chat) | 500 chars |
| Note title | 100 chars |
| Note content | 5000 chars |
| Tag count | 10 |
| Tag length | 30 chars |
| Search query | 100 chars |
| Request body | 10 KB |

---

## 9. Security Controls

### 9.1 Network
- **Bind address**: Hardcoded `127.0.0.1` — never `0.0.0.0` or configurable
- **Port**: Default 8765, CLI override only (`--port`)
- **No HTTPS**: Localhost only, plain HTTP acceptable

### 9.2 Input Validation
- **All inputs**: Length limits enforced at API boundary
- **JSON parsing**: `json.loads()` with try/except, max 10KB body
- **No eval/exec**: Never evaluate user input

### 9.3 Output Encoding (XSS Prevention)
- **HTML responses**: Static files only — no templating
- **JSON responses**: `json.dumps()` — safe by default
- **Frontend rendering**: `textContent` not `innerHTML` for all user data
- **Source badges**: Hardcoded class names, no user input in class

### 9.4 Path Traversal Protection
- **Static files**: `Path(request_path).resolve().is_relative_to(web_root.resolve())`
- **Notes storage**: `Path(notes_dir).resolve()` — all note paths must be under this
- **No file uploads**: Only JSON API, no multipart/form-data

### 9.5 File Type Validation
- **Notes**: Only `.json` files in notes dir are read
- **Static**: Only `.html`, `.js`, `.css` served from `web/`
- **MIME whitelist**: Explicit map, no `mimetypes.guess_type`

### 9.6 Rate Limiting (Basic)
- **Per-IP**: Simple in-memory token bucket (std dict) — 30 req/min
- **Scope**: Chat endpoint only (most expensive)

---

## 10. Testing Strategy & Acceptance Criteria

### 10.1 Unit Tests (`tests/test_mark5_8_study.py`)
| Test | Description |
|------|-------------|
| `test_note_crud` | Create, list, search, retrieve note |
| `test_retrieval_scoring` | Deterministic scores for known queries |
| `test_retrieval_threshold` | Scores < 0.1 excluded |
| `test_router_priority` | Arithmetic > Unknown > KB > Notes > Generation |
| `test_source_labels` | Each route maps to correct badge label |
| `test_input_validation` | Length limits, missing fields, bad JSON |
| `test_path_traversal` | `../../etc/passwd` blocked in static serving |
| `test_xss_prevention` | HTML/JS injection in note content rendered safely |
| `test_bind_address` | Server binds 127.0.0.1 only |
| `test_persistence` | Notes survive server restart |

### 10.2 Integration Tests
- **End-to-end chat flow**: Start server → POST /api/chat → verify route/answer/source
- **Note → chat flow**: Add note → ask question matching note → verify "Study Notes" source
- **Priority verification**: Arithmetic question with matching note → "Calculator" wins

### 10.3 Acceptance Criteria (Phase 3 Demo)
1. **Start server**: `python -m src.study_assistant` → serves on `http://127.0.0.1:8765`
2. **Add note**: UI "Add Note" → title "Python loops" → content "for x in range(5): print(x)" → saves
3. **Ask question**: "How do I loop in Python?" → answer from note, badge "Study Notes"
4. **Arithmetic**: "What is 7 * 8?" → "56", badge "Calculator"
5. **KB fact**: "What is the capital of France?" → "Paris", badge "Knowledge Base"
6. **Unsupported**: "What is the meaning of life?" → "I do not know", badge "Unknown"
7. **Restart**: Stop server, restart → note persists, search works
8. **Security**: Attempt `../../etc/passwd` via static path → 404; XSS payload in note → rendered as text

---

## 11. Exact Proposed Files & Implementation Sequence

### 11.1 Files to Create
| File | Purpose | Approx Lines |
|------|---------|--------------|
| `src/study_assistant.py` | HTTP server, API, note store, retrieval, router integration | ~350 |
| `web/index.html` | Chat UI structure | ~80 |
| `web/app.js` | Frontend logic (fetch, render, badges) | ~150 |
| `web/style.css` | Minimal styling, badge classes | ~60 |
| `tests/test_mark5_8_study.py` | Unit + integration tests | ~200 |

### 11.2 Implementation Sequence (Mark 1 → Mark 2 → Mark 3)

#### Phase 1: Mark 1 — Core Build (Single session)
1. **`src/study_assistant.py`** — Server skeleton, static serving, `/api/chat` proxy to Router
2. **`web/index.html` + `style.css`** — Chat container, message list, input, send button
3. **`web/app.js`** — Fetch `/api/chat`, render messages with source badges
4. **Verify**: Start server, open browser, ask "What is 2+2?" → "Calculator: 4"

#### Phase 2: Mark 2 — Study Notes & Retrieval
5. **Note store** — `NoteStore` class in `study_assistant.py` (CRUD + search)
6. **`/api/notes` + `/api/notes/search`** — Endpoints with validation
7. **Router integration** — Search notes after KB, before Generation; threshold 0.1
8. **Frontend** — "Add Note" modal, note list panel, search integration
9. **Tests** — `test_mark5_8_study.py` with all unit tests
10. **Verify**: Add note → search → chat uses note → badge "Study Notes"

#### Phase 3: Mark 3 — Security Hardening & Polish
11. **Security** — Bind 127.0.0.1, path traversal guard, XSS-safe rendering, input limits, rate limit
12. **Edge cases** — Empty input, Unicode, long inputs, concurrent requests
13. **E2E demo script** — Automated verification of 8 acceptance criteria
14. **Run tests** — `pytest tests/test_mark5_8_study.py -v`
15. **Final report** — Mark 5.8 completion summary

---

## Architectural Trade-offs Summary

| Decision | Trade-off | Rationale |
|----------|-----------|-----------|
| **ThreadingHTTPServer** | No async, limited concurrency | Stdlib only; study app is single-user, low QPS |
| **Keyword overlap retrieval** | No semantic understanding | Deterministic, zero deps, auditable, sufficient for personal notes |
| **JSON file per note** | No ACID, no queries | Simplicity; <1000 notes → in-memory search is instant |
| **No WebSocket** | Poll/refresh for updates | KISS; add later if real-time needed |
| **Hardcoded 127.0.0.1** | Not LAN-accessible | Security by default; matches "offline-first" |
| **Generation = "I do not know"** | No model fallback | Honest; preserves Mark 5.7 fix; model still byte-soup |
| **Study Notes after KB** | Notes can't override verified facts | Calculator/KB are ground truth; notes are user additions |
| **Top-K=5, threshold=0.1** | May miss relevant notes | Tunable constants; conservative to avoid false positives |

---

## Constraints Checklist (All Satisfied)

- [ ] No new dependencies — **stdlib only**
- [ ] Host fixed to 127.0.0.1 — **hardcoded in server**
- [ ] Default port 8765, configurable — **CLI arg `--port`**
- [ ] Notes under `~/.ryukai/notes/` — **with `RYUKAI_NOTES_DIR` env override**
- [ ] Preserve router behavior & benchmark — **router imported unchanged**
- [ ] Calculator/KB not overridden by notes — **priority order enforced**
- [ ] Study note matches include attribution — **`note_id` in response**
- [ ] Generation remains honest refusal — **router unchanged**
- [ ] No arbitrary filesystem access — **pathlib resolve + prefix check**
- [ ] No file uploads — **JSON API only**
- [ ] Minimal architecture — **~640 lines total new code**

---

**Next Step:** Upon approval, invoke `superpowers:writing-plans` to create implementation plan, then begin Phase 1 Mark 1 build.