"""Mark 5.8 Study Assistant — Minimal HTTP server + API + study notes + retrieval."""

import json
import os
import re
import uuid
import hashlib
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote
from typing import Optional, Dict, List, Tuple, Any

# Import existing router
from src.router import Router, RouteType, load_knowledge_base

# ============================================================================
# Configuration
# ============================================================================

DEFAULT_PORT = 8765
BIND_ADDRESS = "127.0.0.1"  # Hardcoded - never configurable
MAX_BODY_SIZE = 10 * 1024  # 10 KB
NOTES_DIR_ENV = "RYUKAI_NOTES_DIR"
DEFAULT_NOTES_DIR = Path.home() / ".ryukai" / "notes"
DEFAULT_DOCSTORE_DIR = Path.home() / ".ryukai" / "docstore"
DEFAULT_DOCS_ROOT = Path(__file__).parent.parent / "data" / "import"

# Input limits
MAX_QUESTION_LEN = 500
MAX_NOTE_TITLE_LEN = 100
MAX_NOTE_CONTENT_LEN = 5000
MAX_TAG_COUNT = 10
MAX_TAG_LEN = 30
MAX_SEARCH_QUERY_LEN = 100

# Retrieval config
RETRIEVAL_TOP_K = 5
RETRIEVAL_THRESHOLD = 0.1

# Mark 5.15 Phase 3.6.6: deterministic query-side alias expansion (T1, chosen
# in 3.6.5 with 0 new false positives on the frozen 34-question baseline).
# Appends known synonym terms to a query's token list — no fuzzy matching.
QUERY_ALIASES = {
    "javascript": ("js",),
    "cross-site scripting": ("xss",),
}

# Frozen 3.6.4 S-lane document set: the 4 verified-clean CT601-N source files
# (046/047/052/057). Lane S/W boundary is doc-level, not subject-code-level.
S_LANE_DOC_IDS = frozenset({
    "doc-9de2dba4242da78e",
    "doc-fd9bdd1401a77d94",
    "doc-a1ad598f66c898d0",
    "doc-e141686cdf4e9fe7",
})

# Rate limiting (per IP, chat endpoint only)
RATE_LIMIT_WINDOW = 60  # seconds
RATE_LIMIT_MAX_REQUESTS = 30

# Static file MIME types
MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".json": "application/json; charset=utf-8",
    ".woff2": "font/woff2",
    ".map": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}

# Mark 5.14: supported frontend navigation routes (React SPA). The server
# returns the built entry point for these; unknown paths still 404.
SPA_ROUTES = ("/study", "/documents", "/notes", "/about")

# Source label mapping
SOURCE_LABELS = {
    RouteType.ARITHMETIC: "Calculator",
    RouteType.KNOWLEDGE: "Knowledge Base",
    RouteType.GENERATION: "Unknown",
    RouteType.UNKNOWN: "Unknown",
}
# New internal route type for study notes
STUDY_NOTES_ROUTE = "study_notes"
SOURCE_LABELS_STUDY = "Study Notes"

# Mark 5.11: provenance fields carried in the chat response when the answer
# comes from an ingested document chunk. Excerpt capped for UI readability.
_DOC_EXCERPT_MAX = 500


def _excerpt(text: str, limit: int = _DOC_EXCERPT_MAX) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "…"


def _lane_of(row: Dict[str, Any]) -> str:
    """Mark 5.15 3.6.6: classify a retrieval row by source lane.

    P = user note (no doc object); S = chunk of a frozen clean-subject doc;
    W = chunk of any other (wider) doc. Pure post-processing on existing
    rows — no new index or schema.
    """
    doc = row.get("doc")
    if not doc:
        return "P"
    return "S" if doc.get("doc_id") in S_LANE_DOC_IDS else "W"


def _reproduce_chat(
    router,
    note_store,
    question: str,
    context: Optional[List[str]] = None,
    subject: Optional[str] = None,
) -> Dict[str, Any]:
    """Single source of truth for the chat decision (handler + tests share it).

    Mirrors the 4-stage router path; on GENERATION the notes store is
    consulted (TF-IDF-lite) and the top hit becomes the answer with
    source "Study Notes". When the top hit is an ingested document chunk,
    the response also carries its provenance block and a short excerpt.
    No generative answering: a miss is the literal "I do not know".

    ``context`` is the list of the user's most recent preceding questions
    (oldest first). Follow-up questions are often fragments ("explain Prolog
    grading") whose topical terms alone retrieve the wrong subject, so the
    previous questions' topical terms are folded into retrieval (Mark 5.14.1).

    Mark 5.15 Phase 3.6.6 — scope-aware routing:
    * ``subject`` given: lane S (the selected subject's verified-clean
      docs) is the primary evidence lane, P (user notes) is a separate
      visible group, and W (wider corpus) is discovery-only — it is never
      authoritative and carries no citations. The answer comes from S,
      else P; there is no silent broadening into W.
    * ``subject`` absent: the answer comes from P rows only; S and W rows
      are surfaced discovery-only, and with no matching personal note the
      route abstains ("I do not know"). No subject is assumed.
    Personal notes are always reported with their original title/content
    verbatim (a misleading note is surfaced as the user's record, never
    corrected or replaced). Citation/provenance fields are attached only to
    rows that actually carry a source doc object — nothing is invented.
    All pre-3.6.6 response keys are unchanged; new fields are additive.
    """
    route_type, answer = router.route(question)
    note_id = None
    source = SOURCE_LABELS.get(route_type, "Unknown")
    doc = None
    excerpt = None
    groups = None

    if route_type.value == RouteType.GENERATION.value:
        rows = note_store.search(question, context=context)
        lanes = {
            "P": [r for r in rows if _lane_of(r) == "P"],
            "S": [r for r in rows if _lane_of(r) == "S"],
            "W": [r for r in rows if _lane_of(r) == "W"],
        }
        groups = {
            "P": {
                "label": "Personal notes",
                "rows": lanes["P"],
                "citation_eligible": False,
                "discovery_only": False,
            },
            "S": {
                "label": "Selected subject (primary evidence)",
                "rows": lanes["S"],
                "citation_eligible": subject is not None,
                "discovery_only": subject is None,
            },
            "W": {
                "label": "Wider corpus (discovery only)",
                "rows": lanes["W"],
                "citation_eligible": False,
                "discovery_only": True,
                "w_citations_allowed": False,
            },
        }
        if subject:
            # Subject mode: S primary, else P. W never answers.
            best = lanes["S"][0] if lanes["S"] else (lanes["P"][0] if lanes["P"] else None)
        else:
            # No-subject mode: never assume a subject; P-only answer.
            best = lanes["P"][0] if lanes["P"] else None
        if best:
            answer = best["content"]
            source = SOURCE_LABELS_STUDY
            note_id = best["id"]
            route_type = STUDY_NOTES_ROUTE
            doc = best.get("doc")
            excerpt = _excerpt(answer)
        # else: clean abstention — keep the router's "I do not know".

    return {
        "route": route_type.value if hasattr(route_type, "value") else str(route_type),
        "answer": answer,
        "source": source,
        "note_id": note_id,
        "doc": doc,
        "excerpt": excerpt,
        "groups": groups,
    }

# ============================================================================
# Note Store
# ============================================================================

class NoteStore:
    """File-based note storage with deterministic retrieval."""

    STOPWORDS = frozenset({
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
        "to", "was", "were", "will", "with", "i", "you", "we", "they",
        "this", "that", "what", "when", "where", "who", "why", "how",
        "do", "does", "did", "can", "could", "should", "would", "may",
        "might", "must", "my", "your", "our", "their", "his", "her",
        "me", "him", "us", "them", "mine", "yours", "ours", "theirs"
    })

    # Question-verbs / boilerplate words that carry no topical signal (Mark
    # 5.14.1). Excluded from TF-IDF scoring so that a question is matched on
    # its subject ("peas", "bfs") rather than on how it is phrased
    # ("explain", "example"). Without this, question-bank catalog pages that
    # list every question verb outrank the real definition pages.
    GENERIC = frozenset({
        "explain", "describes", "describe", "definition", "define", "defined",
        "difference", "differences", "differentiate", "distinguishes",
        "between", "example", "examples", "exampled", "suitable", "using",
        "structure", "structures", "representation", "represent",
        "types", "type", "briefly", "discuss", "discussed", "outline",
        "mention", "notes", "note", "following", "above", "below", "given",
        "part", "parts", "list", "lists", "system", "systems", "questions",
        "question", "answer", "answers", "vs", "meaning", "meaningful",
        # Academic question boilerplate (Mark 5.15 3.6.7): these appear in
        # almost every textbook-style question and have no topical signal.
        "which", "what", "how", "why", "when", "where", "who",
        "book", "show", "shows", "showing", "shown",
        "some", "problems", "problem", "figure", "figures", "fig",
        "chapter", "chapters", "section", "sections",
        "page", "pages", "reference", "references",
    })

    def __init__(self, notes_dir: Path):
        self.notes_dir = notes_dir
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.notes_dir / "index.json"
        self._index: List[Dict[str, Any]] = []
        self._notes_cache: Dict[str, Dict[str, Any]] = {}
        self._load_index()

    def _load_index(self):
        if self.index_path.exists():
            try:
                self._index = json.loads(self.index_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._index = []
        else:
            self._index = []
        self._notes_cache.clear()

    def _save_index(self):
        # Atomic write: temp file + rename
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._index, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.index_path)

    def _note_path(self, note_id: str) -> Path:
        return self.notes_dir / f"{note_id}.json"

    def _validate_note_data(self, title: str, content: str, tags: List[str]) -> Optional[str]:
        if not title or not title.strip():
            return "Title is required"
        if len(title) > MAX_NOTE_TITLE_LEN:
            return f"Title too long (max {MAX_NOTE_TITLE_LEN} chars)"
        if not content or not content.strip():
            return "Content is required"
        if len(content) > MAX_NOTE_CONTENT_LEN:
            return f"Content too long (max {MAX_NOTE_CONTENT_LEN} chars)"
        if len(tags) > MAX_TAG_COUNT:
            return f"Too many tags (max {MAX_TAG_COUNT})"
        for tag in tags:
            if not tag or len(tag) > MAX_TAG_LEN:
                return f"Invalid tag (max {MAX_TAG_LEN} chars)"
        return None

    def create(self, title: str, content: str, tags: List[str]) -> Dict[str, Any]:
        err = self._validate_note_data(title, content, tags)
        if err:
            raise ValueError(err)

        note_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        note = {
            "id": note_id,
            "title": title.strip(),
            "content": content.strip(),
            "tags": [t.strip() for t in tags if t.strip()],
            "created": now,
            "source": "user"
        }

        # Atomic write
        tmp = self._note_path(note_id).with_suffix(".tmp")
        tmp.write_text(json.dumps(note, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._note_path(note_id))

        # Update index
        self._index.append({
            "id": note_id,
            "title": note["title"],
            "tags": note["tags"],
            "created": now
        })
        self._save_index()

        return note

    def upsert_note(self, note: Dict[str, Any]) -> Dict[str, Any]:
        """Deterministic upsert by caller-provided id (document-import path).

        Idempotent: re-ingesting the same chunk is a no-op. Used only by
        the ingestion pipeline; user notes go through create() as before.
        """
        note_id = note["id"]
        note.setdefault("created", "")
        if self._note_path(note_id).exists():
            if not any(e["id"] == note_id for e in self._index):
                self._index.append({
                    "id": note_id, "title": note.get("title", ""),
                    "tags": note.get("tags", []),
                    "created": note.get("created", "")
                })
                self._save_index()
            return note

        tmp = self._note_path(note_id).with_suffix(".tmp")
        tmp.write_text(json.dumps(note, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._note_path(note_id))
        self._index.append({
            "id": note_id, "title": note.get("title", ""),
            "tags": note.get("tags", []), "created": note.get("created", "")
        })
        self._save_index()
        return note

    def get(self, note_id: str) -> Optional[Dict[str, Any]]:
        if note_id in self._notes_cache:
            return self._notes_cache[note_id]
        path = self._note_path(note_id)
        if not path.exists():
            return None
        try:
            note = json.loads(path.read_text(encoding="utf-8"))
            self._notes_cache[note_id] = note
            return note
        except (json.JSONDecodeError, OSError):
            return None

    def list(self) -> List[Dict[str, Any]]:
        return self._index.copy()

    def search(self, query: str, context: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Deterministic keyword overlap scoring (TF-IDF-lite).

        ``context`` optionally lists the user's preceding questions (oldest
        first); their topical terms are folded in at reduced weight so a
        follow-up fragment retrieves the subject under discussion (Mark 5.14.1).
        """
        if not query or not query.strip():
            return []

        query_terms = self._tokenize(query)
        # Mark 5.15 3.6.6 (T1): deterministic alias expansion for known
        # tokenizer-miss phrases; no-op on queries without them.
        low = query.lower()
        for phrase, terms in QUERY_ALIASES.items():
            if phrase in low:
                query_terms.extend(t for t in terms if t not in query_terms)
        if query_terms:
            return self._search_tfidf(query_terms, context=context)
        # Fallback for stopword-only / single-char queries ("for", "a"):
        # case-insensitive substring match, stable by creation order.
        return self._search_substring(query)

    def _search_tfidf(self, query_terms: List[str], context: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        # Load all notes
        notes = []
        for idx_entry in self._index:
            note = self.get(idx_entry["id"])
            if note:
                notes.append(note)

        if not notes:
            return []

        # Informative terms = query_terms minus GENERIC; these drive scoring.
        informative = [t for t in query_terms if t not in self.GENERIC]
        if not informative:
            # Every query term is generic/stopword; nothing topical to rank on.
            return []

        # Compute IDF for informative terms only
        N = len(notes)
        idf = {}
        for term in informative:
            df = sum(1 for n in notes if term in self._tokenize(n["title"] + " " + n["content"] + " " + " ".join(n["tags"])))
            if df > 0:
                idf[term] = (N / df) ** 0.5  # sqrt for dampening
            else:
                idf[term] = 0.0

        # Fold in preceding-context terms (Mark 5.14.1 follow-up fix).
        # Context terms add weight <1.0 so they assist but do not dominate.
        ctx_weights: Dict[str, float] = {}
        if context:
            ctx_terms = [t for t in self._tokenize(" ".join(context)) if t not in self.STOPWORDS and len(t) > 1]
            for t in ctx_terms:
                if t not in self.GENERIC:
                    ctx_weights[t] = ctx_weights.get(t, 0.0) + 0.3  # reduced weight

        # Score each note
        results = []
        for note in notes:
            note_text = note["title"] + " " + note["content"] + " " + " ".join(note["tags"])
            note_terms = self._tokenize(note_text)

            # TF for informative query terms (binary presence = 1, not raw count)
            tf = {term: 1 if term in note_terms else 0 for term in informative}

            # TF-IDF base score from informative terms
            score = sum(tf.get(t, 0) * idf.get(t, 0) for t in informative)

            # Add context term contribution if any overlap
            for ct, cw in ctx_weights.items():
                if ct in note_terms:
                    score += cw * idf.get(ct, 0.0)

            if score >= RETRIEVAL_THRESHOLD:
                matched = [t for t in informative if tf.get(t, 0) > 0]
                if not matched:
                    continue
                row = {
                    "id": note["id"],
                    "title": note["title"],
                    "content": note["content"],
                    "tags": note["tags"],
                    "created": note["created"],
                    "score": round(score, 4),
                    "matched_terms": matched
                }
                if "doc" in note:
                    row["doc"] = note["doc"]
                results.append(row)

        # Sort by score desc, with lane priority tiebreaker (S > P > W), cap per-document, limit to top-K
        # Lane priority: S=3, P=2, W=1
        def lane_priority(r):
            if not r.get("doc"):
                return 2  # P
            doc_id = r["doc"].get("doc_id", "")
            if doc_id in S_LANE_DOC_IDS:
                return 3  # S
            return 1  # W

        results.sort(key=lambda x: (x["score"], lane_priority(x)), reverse=True)
        return self._cap_documents(results[:RETRIEVAL_TOP_K])

    def _cap_documents(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Prevent >2 chunks of one document from occupying top-K."""
        out, seen = [], {}
        for r in results:
            doc = r.get("doc")
            key = doc.get("doc_id") if doc else None
            if key is not None:
                seen[key] = seen.get(key, 0) + 1
                if seen[key] > 2:
                    continue
            out.append(r)
        return out

    def _search_substring(self, query: str) -> List[Dict[str, Any]]:
        """Fallback for queries whose terms all tokenize to nothing (e.g. 'for').

        Single-char queries are too degenerate to match; they return [].
        Otherwise: case-insensitive substring match, scored by occurrence
        count, stable by creation order.
        """
        q = query.strip().lower()
        if len(q) < 2:
            return []

        notes = []
        for idx_entry in self._index:
            note = self.get(idx_entry["id"])
            if note:
                notes.append(note)

        results = []
        for note in notes:
            text = (note["title"] + " " + note["content"] + " " + " ".join(note["tags"])).lower()
            count = text.count(q)
            if count > 0:
                row = {
                    "id": note["id"],
                    "title": note["title"],
                    "content": note["content"],
                    "tags": note["tags"],
                    "created": note["created"],
                    "score": count,
                    "matched_terms": [q]
                }
                if "doc" in note:
                    row["doc"] = note["doc"]
                results.append(row)

        results.sort(key=lambda x: x["score"], reverse=True)
        return self._cap_documents(results[:RETRIEVAL_TOP_K])

    def _tokenize(self, text: str) -> List[str]:
        tokens = re.findall(r'\w+', text.lower())
        return [t for t in tokens if t not in self.STOPWORDS and len(t) > 1]


# ============================================================================
# Rate Limiter (simple in-memory token bucket per IP)
# ============================================================================

class RateLimiter:
    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window = window_seconds
        self._buckets: Dict[str, List[float]] = {}

    def check(self, ip: str) -> bool:
        import time
        now = time.time()
        if ip not in self._buckets:
            self._buckets[ip] = []
        # Remove old entries
        self._buckets[ip] = [t for t in self._buckets[ip] if now - t < self.window]
        if len(self._buckets[ip]) >= self.max_requests:
            return False
        self._buckets[ip].append(now)
        return True


# ============================================================================
# Document Library (Mark 5.13 Phase 4)
# ============================================================================

_DOC_ID_RE = re.compile(r"^doc-[0-9a-f]{16}$")


class DocumentLibrary:
    """Reads the imported-doc store (docstore) and locates source PDFs.

    A document row is only openable when its record's SHA-256 matches a PDF
    file actually present under docs_root; the bytes are re-hashed before
    serving so a stale record never leaks the wrong file. No endpoint ever
    accepts a filesystem path — only content-derived doc ids.
    """

    def __init__(self, docstore_dir: Path, docs_root: Path):
        self.docstore_dir = Path(docstore_dir)
        self.docs_root = Path(docs_root)
        self._records = None
        self._sha_map = None

    def _load_records(self) -> List[Dict[str, Any]]:
        if self._records is None:
            records = []
            docs_dir = self.docstore_dir / "docs"
            if docs_dir.is_dir():
                for p in sorted(docs_dir.glob("*.json")):
                    try:
                        rec = json.loads(p.read_text(encoding="utf-8"))
                    except (json.JSONDecodeError, OSError):
                        continue
                    if isinstance(rec, dict) and rec.get("doc_id"):
                        records.append(rec)
            records.sort(key=lambda r: (
                r.get("subject_code") or "",
                (r.get("filename") or "").lower(),
                r.get("doc_id") or ""))
            self._records = records
        return self._records

    def _sha_index(self) -> Dict[str, Path]:
        if self._sha_map is None:
            m: Dict[str, Path] = {}
            if self.docs_root.is_dir():
                for p in sorted(self.docs_root.rglob("*.pdf")):
                    try:
                        m[hashlib.sha256(p.read_bytes()).hexdigest()] = p
                    except OSError:
                        continue
            self._sha_map = m
        return self._sha_map

    def list_documents(self) -> List[Dict[str, Any]]:
        sha_map = self._sha_index()
        out = []
        for rec in self._load_records():
            row = {k: rec.get(k) for k in (
                "doc_id", "subject_code", "subject_name", "filename",
                "sha256", "page_count")}
            row["source"] = rec.get("subject_name")
            path = sha_map.get(rec.get("sha256"))
            row["pdf_present"] = path is not None
            out.append(row)
        return out

    def resolve_pdf(self, doc_id: str):
        """Return (record, pdf_path) for a known doc_id, or (None, None)."""
        if not _DOC_ID_RE.match(doc_id or ""):
            return None, None
        record = None
        try:
            record = json.loads(
                (self.docstore_dir / "docs" / f"{doc_id}.json").read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None, None
        if not record or record.get("doc_id") != doc_id:
            return None, None
        path = self._sha_index().get(record.get("sha256") or "")
        if path is None:
            return None, None
        try:
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                return None, None  # file changed after import: refuse to guess
        except OSError:
            return None, None
        return record, path


# ============================================================================
# HTTP Handler
# ============================================================================

class StudyAssistantHandler(BaseHTTPRequestHandler):
    router: Router = None
    note_store: NoteStore = None
    rate_limiter: RateLimiter = None
    web_root: Path = None
    legacy_root: Path = None
    spa_routes: tuple = ()
    doc_library: DocumentLibrary = None

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path in self.spa_routes:
            self._serve_static("index.html")
        elif path.startswith("/web/"):
            self._serve_legacy_static(path[5:])  # remove leading /web/
        elif path == "/api/notes":
            self._handle_list_notes(parsed)
        elif path == "/api/notes/search":
            self._handle_search_notes(parsed)
        elif path.startswith("/api/notes/"):
            self._handle_get_note(path[len("/api/notes/"):])
        elif path == "/api/documents":
            self._handle_documents()
        elif path.startswith("/pdf/"):
            self._handle_pdf(path[len("/pdf/"):])
        else:
            # Mark 5.14: unknown non-API paths serve a static file from web_root
            # (e.g. /assets/* hashed bundles); traversal-checked in _serve_static.
            # Falls through to 404 when no such file exists.
            self._serve_static(path.lstrip("/"))

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/chat":
            self._handle_chat()
        elif path == "/api/notes":
            self._handle_create_note()
        else:
            self._send_error(404, "NOT_FOUND", "Not found")

    def _read_json_body(self) -> Optional[Dict]:
        content_length = self.headers.get("Content-Length")
        if not content_length:
            return None
        try:
            length = int(content_length)
        except ValueError:
            return None
        if length > MAX_BODY_SIZE:
            return None
        try:
            body = self.rfile.read(length).decode("utf-8")
            return json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None

    def _send_json(self, status: int, data: Dict):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _send_error(self, status: int, code: str, message: str, details: Dict = None):
        error = {"code": code, "message": message}
        if details:
            error["details"] = details
        self._send_json(status, {"error": error})

    def _serve_static(self, rel_path: str):
        # Path traversal protection
        requested = (self.web_root / rel_path).resolve()
        if not requested.is_relative_to(self.web_root.resolve()):
            self._send_error(404, "NOT_FOUND", "Not found")
            return

        if not requested.exists() or not requested.is_file():
            self._send_error(404, "NOT_FOUND", "Not found")
            return

        suffix = requested.suffix.lower()
        mime = MIME_TYPES.get(suffix, "application/octet-stream")

        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.end_headers()
        self.wfile.write(requested.read_bytes())

    def _serve_legacy_static(self, rel_path: str):
        # Mark 5.14: /web/* always serves the legacy UI from web/ (never
        # from dist/), so existing tests and old bookmarks keep working.
        root = self.legacy_root
        if root is None:
            self._send_error(404, "NOT_FOUND", "Not found")
            return
        requested = (root / rel_path).resolve()
        if not requested.is_relative_to(root.resolve()):
            self._send_error(404, "NOT_FOUND", "Not found")
            return
        if not requested.exists() or not requested.is_file():
            self._send_error(404, "NOT_FOUND", "Not found")
            return
        mime = MIME_TYPES.get(requested.suffix.lower(), "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.end_headers()
        self.wfile.write(requested.read_bytes())

    def _handle_chat(self):
        # Rate limiting
        client_ip = self.client_address[0]
        if not self.rate_limiter.check(client_ip):
            self._send_error(429, "RATE_LIMITED", "Too many requests")
            return

        body = self._read_json_body()
        if not body:
            self._send_error(400, "VALIDATION_ERROR", "Invalid JSON body")
            return

        question = body.get("question")
        if not isinstance(question, str):
            self._send_error(400, "VALIDATION_ERROR", "Question must be a string")
            return

        question = question.strip()
        if not question:
            self._send_error(400, "VALIDATION_ERROR", "Question cannot be empty")
            return

        if len(question) > MAX_QUESTION_LEN:
            self._send_error(400, "VALIDATION_ERROR", f"Question too long (max {MAX_QUESTION_LEN} chars)")
            return

        # Mark 5.15 3.6.6: optional subject selection. String-or-null; empty
        # or whitespace means no subject. An invalid type is a 400, not a guess.
        raw_subject = body.get("subject", None)
        if raw_subject is not None and not isinstance(raw_subject, str):
            self._send_error(400, "VALIDATION_ERROR", "Subject must be a string or null")
            return
        subject = raw_subject.strip() if isinstance(raw_subject, str) and raw_subject.strip() else None

        # Route through existing router (Arithmetic -> Unknown -> Knowledge -> Generation)
        out = _reproduce_chat(self.router, self.note_store, question, subject=subject)
        self._send_json(200, out)

    def _handle_create_note(self):
        body = self._read_json_body()
        if not body:
            self._send_error(400, "VALIDATION_ERROR", "Invalid JSON body")
            return

        title = body.get("title")
        content = body.get("content")
        tags = body.get("tags", [])

        if not isinstance(title, str) or not isinstance(content, str) or not isinstance(tags, list):
            self._send_error(400, "VALIDATION_ERROR", "Invalid field types")
            return

        try:
            note = self.note_store.create(title, content, tags)
            self._send_json(201, note)
        except ValueError as e:
            self._send_error(400, "VALIDATION_ERROR", str(e))

    def _handle_list_notes(self, parsed=None):
        notes = self.note_store.list()
        # Mark 5.13: optional ?source=user|documents filter. Index entries lack
        # a source field; ingested document chunks carry the "ch-" id prefix.
        source = parse_qs(parsed.query).get("source", [""])[0] if parsed else ""
        if source in ("user", "documents"):
            is_document = source == "documents"
            notes = [n for n in notes
                     if n["id"].startswith("ch-") == is_document]
        self._send_json(200, {"notes": notes, "total": len(notes)})

    def _handle_get_note(self, note_id: str):
        note = self.note_store.get(note_id)
        if note is None:
            self._send_error(404, "NOT_FOUND", "Note not found")
            return
        self._send_json(200, note)

    def _handle_search_notes(self, parsed):
        query = parse_qs(parsed.query).get("q", [""])[0]
        if not query or not query.strip():
            self._send_error(400, "VALIDATION_ERROR", "Query parameter 'q' required")
            return
        if len(query) > MAX_SEARCH_QUERY_LEN:
            self._send_error(400, "VALIDATION_ERROR", f"Query too long (max {MAX_SEARCH_QUERY_LEN} chars)")
            return

        results = self.note_store.search(query)
        self._send_json(200, {
            "results": results,
            "query": query,
            "total": len(results)
        })

    def _handle_documents(self):
        rows = self.doc_library.list_documents()
        subject_code = next((r["subject_code"] for r in rows if r.get("subject_code")), None)
        subject_name = next((r["subject_name"] for r in rows if r.get("subject_name")), None)
        self._send_json(200, {
            "documents": rows,
            "total": len(rows),
            "subject_code": subject_code,
            "subject_name": subject_name,
        })

    def _handle_pdf(self, raw_id: str):
        doc_id = unquote(raw_id.strip())
        if not _DOC_ID_RE.match(doc_id):
            self._send_error(400, "VALIDATION_ERROR", "Invalid document id")
            return
        record, path = self.doc_library.resolve_pdf(doc_id)
        if record is None or path is None:
            self._send_error(404, "DOC_NOT_FOUND", "Document PDF not found")
            return
        body = path.read_bytes()
        filename = record.get("filename") or path.name
        self.send_response(200)
        self.send_header("Content-Type", "application/pdf")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        # Suppress default log noise
        pass


# ============================================================================
# Server Entry Point
# ============================================================================

def create_server(port: int = DEFAULT_PORT, notes_dir: Optional[Path] = None,
                  docstore_dir: Optional[Path] = None,
                  docs_root: Optional[Path] = None) -> ThreadingHTTPServer:
    if notes_dir is None:
        notes_dir = Path(os.environ.get(NOTES_DIR_ENV, DEFAULT_NOTES_DIR))

    legacy_root = Path(__file__).parent.parent / "web"
    if not legacy_root.exists():
        raise RuntimeError(f"Web root not found: {legacy_root}")
    # Mark 5.14: serve the built React app from web/dist when present;
    # legacy static files remain reachable under /web/* from web/.
    dist_root = legacy_root / "dist"
    web_root = dist_root if dist_root.exists() else legacy_root

    # Initialize shared components
    StudyAssistantHandler.router = Router(device="cpu")
    StudyAssistantHandler.note_store = NoteStore(notes_dir)
    StudyAssistantHandler.rate_limiter = RateLimiter(RATE_LIMIT_MAX_REQUESTS, RATE_LIMIT_WINDOW)
    StudyAssistantHandler.web_root = web_root
    StudyAssistantHandler.legacy_root = legacy_root
    StudyAssistantHandler.spa_routes = SPA_ROUTES
    StudyAssistantHandler.doc_library = DocumentLibrary(
        docstore_dir or Path(os.environ.get("RYUKAI_DOCSTORE_DIR", DEFAULT_DOCSTORE_DIR)),
        docs_root or DEFAULT_DOCS_ROOT,
    )

    server = ThreadingHTTPServer((BIND_ADDRESS, port), StudyAssistantHandler)
    return server


def main():
    import argparse
    parser = argparse.ArgumentParser(description="RYUKAI Mark 5.8 Study Assistant")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Port (default: {DEFAULT_PORT})")
    parser.add_argument("--notes-dir", type=Path, help=f"Notes directory (default: {DEFAULT_NOTES_DIR})")
    args = parser.parse_args()

    notes_dir = args.notes_dir or Path(os.environ.get(NOTES_DIR_ENV, DEFAULT_NOTES_DIR))

    print(f"Starting RYUKAI Mark 5.8 Study Assistant")
    print(f"  Bind: {BIND_ADDRESS}:{args.port}")
    print(f"  Notes: {notes_dir}")

    try:
        server = create_server(args.port, notes_dir)
    except OSError as e:
        print(f"\nCould not start the server: {e}")
        if "address already in use" in str(e).lower():
            print(f"Port {args.port} is already in use. Close the other instance or start with --port <other-port>.")
        raise SystemExit(1)

    print(f"  Web: http://{BIND_ADDRESS}:{args.port}/")
    print("  Stop with Ctrl+C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()