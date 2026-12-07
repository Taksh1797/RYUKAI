"""Mark 5.8 Study Assistant — Minimal HTTP server + API + study notes + retrieval."""

import json
import os
import re
import uuid
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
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

# Rate limiting (per IP, chat endpoint only)
RATE_LIMIT_WINDOW = 60  # seconds
RATE_LIMIT_MAX_REQUESTS = 30

# Static file MIME types
MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
}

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

    def __init__(self, notes_dir: Path):
        self.notes_dir = notes_dir
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.notes_dir / "index.json"
        self._index: List[Dict[str, Any]] = []
        self._load_index()

    def _load_index(self):
        if self.index_path.exists():
            try:
                self._index = json.loads(self.index_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._index = []
        else:
            self._index = []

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

    def get(self, note_id: str) -> Optional[Dict[str, Any]]:
        path = self._note_path(note_id)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def list(self) -> List[Dict[str, Any]]:
        return self._index.copy()

    def search(self, query: str) -> List[Dict[str, Any]]:
        """Deterministic keyword overlap scoring (TF-IDF-lite)."""
        if not query or not query.strip():
            return []

        query_terms = self._tokenize(query)
        if query_terms:
            return self._search_tfidf(query_terms)
        # Fallback for stopword-only / single-char queries ("for", "a"):
        # case-insensitive substring match, stable by creation order.
        return self._search_substring(query)

    def _search_tfidf(self, query_terms: List[str]) -> List[Dict[str, Any]]:
        # Load all notes
        notes = []
        for idx_entry in self._index:
            note = self.get(idx_entry["id"])
            if note:
                notes.append(note)

        if not notes:
            return []

        # Compute IDF for each query term
        N = len(notes)
        idf = {}
        for term in query_terms:
            df = sum(1 for n in notes if term in self._tokenize(n["title"] + " " + n["content"] + " " + " ".join(n["tags"])))
            if df > 0:
                idf[term] = (N / df) ** 0.5  # sqrt for dampening
            else:
                idf[term] = 0.0

        # Score each note
        results = []
        for note in notes:
            note_text = note["title"] + " " + note["content"] + " " + " ".join(note["tags"])
            note_terms = self._tokenize(note_text)

            # TF for query terms
            tf = {term: note_terms.count(term) for term in query_terms}

            # TF-IDF score
            score = sum(tf.get(t, 0) * idf.get(t, 0) for t in query_terms)

            if score >= RETRIEVAL_THRESHOLD:
                matched = [t for t in query_terms if tf.get(t, 0) > 0]
                results.append({
                    "id": note["id"],
                    "title": note["title"],
                    "content": note["content"],
                    "tags": note["tags"],
                    "created": note["created"],
                    "score": round(score, 4),
                    "matched_terms": matched
                })

        # Sort by score desc, limit to top-K
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:RETRIEVAL_TOP_K]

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
                results.append({
                    "id": note["id"],
                    "title": note["title"],
                    "content": note["content"],
                    "tags": note["tags"],
                    "created": note["created"],
                    "score": count,
                    "matched_terms": [q]
                })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:RETRIEVAL_TOP_K]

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
# HTTP Handler
# ============================================================================

class StudyAssistantHandler(BaseHTTPRequestHandler):
    router: Router = None
    note_store: NoteStore = None
    rate_limiter: RateLimiter = None
    web_root: Path = None

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/":
            self._serve_static("index.html")
        elif path.startswith("/web/"):
            self._serve_static(path[5:])  # remove leading /web/
        elif path == "/api/notes":
            self._handle_list_notes()
        elif path == "/api/notes/search":
            self._handle_search_notes(parsed)
        elif path.startswith("/api/notes/"):
            self._handle_get_note(path[len("/api/notes/"):])
        else:
            self._send_error(404, "NOT_FOUND", "Not found")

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

        # Route through existing router (Arithmetic -> Unknown -> Knowledge -> Generation)
        route_type, answer = self.router.route(question)

        # Check study notes if KB didn't match (after KB, before Generation)
        note_id = None
        source = SOURCE_LABELS.get(route_type, "Unknown")

        if route_type == RouteType.GENERATION:
            # Search study notes
            results = self.note_store.search(question)
            if results:
                best = results[0]
                answer = best["content"]
                source = SOURCE_LABELS_STUDY
                note_id = best["id"]
                route_type = STUDY_NOTES_ROUTE  # internal marker

        self._send_json(200, {
            "route": route_type.value if hasattr(route_type, 'value') else str(route_type),
            "answer": answer,
            "source": source,
            "note_id": note_id
        })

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

    def _handle_list_notes(self):
        notes = self.note_store.list()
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

    def log_message(self, format, *args):
        # Suppress default log noise
        pass


# ============================================================================
# Server Entry Point
# ============================================================================

def create_server(port: int = DEFAULT_PORT, notes_dir: Optional[Path] = None) -> ThreadingHTTPServer:
    if notes_dir is None:
        notes_dir = Path(os.environ.get(NOTES_DIR_ENV, DEFAULT_NOTES_DIR))

    web_root = Path(__file__).parent.parent / "web"
    if not web_root.exists():
        raise RuntimeError(f"Web root not found: {web_root}")

    # Initialize shared components
    StudyAssistantHandler.router = Router(device="cpu")
    StudyAssistantHandler.note_store = NoteStore(notes_dir)
    StudyAssistantHandler.rate_limiter = RateLimiter(RATE_LIMIT_MAX_REQUESTS, RATE_LIMIT_WINDOW)
    StudyAssistantHandler.web_root = web_root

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
    print(f"  Web: http://{BIND_ADDRESS}:{args.port}/")

    server = create_server(args.port, notes_dir)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()