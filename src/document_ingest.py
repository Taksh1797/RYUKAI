"""Mark 5.11 — deterministic document ingestion (PDF, no OCR, offline).

Reads ONLY the allowlisted import directory, validates extension + size,
fingerprinting with SHA-256, deduplicates by content hash, and extracts
text per page with pypdf. Malformed/encrypted/empty files are reported as
errors, never treated as valid empty documents. No network.

Document records live in <store>/docs/<doc_id>.json; the dedup manifest
is <store>/manifest.json (sha256 -> doc record), kept outside docs/ so a
failed extraction writes nothing retrievable.
"""
import hashlib
import io
import json
from pathlib import Path

from pypdf import PdfReader

DEFAULT_MAX_FILE_SIZE = 10 * 1000 * 1000  # 10 MB
ALLOWED_EXTENSIONS = (".pdf",)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _doc_id_for(sha256_hex: str) -> str:
    return "doc-" + sha256_hex[:16]


def _load_manifest(manifest_path: Path) -> dict:
    if manifest_path.exists():
        try:
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_manifest(manifest_path: Path, manifest: dict):
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    tmp.replace(manifest_path)


def _extract_pages(data: bytes) -> list:
    """Per-page text via pypdf. Raises ValueError/PdfReadError on bad input.

    An empty user password is a PDF export setting, not protection: such
    files (is_encrypted but readable without any secret) are opened.
    Genuinely password-protected files still raise.
    """
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and reader.decrypt(b"") <= 0:
        raise ValueError("PDF is encrypted (password required)")
    return [(page.extract_text() or "") for page in reader.pages]


def import_documents(import_dir: Path, store_dir: Path, *,
                     subject_code: str, subject_name: str,
                     max_file_size: int = DEFAULT_MAX_FILE_SIZE,
                     allowed_extensions=ALLOWED_EXTENSIONS,
                     only_files=None) -> dict:
    """Ingest every top-level file in the allowlisted import_dir.

    `only_files` (optional, set of filenames) limits the call to exactly
    those files: unlisted files are not read and not reported. Used by
    controlled corpus imports to keep unrelated material out by policy.

    Returns {"files": [{filename, status, ...}]} with status one of
    ok | duplicate | rejected | error. Idempotent: re-running with
    unchanged content yields duplicate entries, no new records.
    """
    import_dir = Path(import_dir)
    store_dir = Path(store_dir)
    if not import_dir.is_dir():
        return {"files": [], "changed": False}
    docs_dir = store_dir / "docs"
    manifest_path = store_dir / "manifest.json"
    manifest = _load_manifest(manifest_path)

    entries = []
    changed = False
    for path in sorted(import_dir.iterdir()):
        if not path.is_file():
            continue  # subdirectories are never read or followed
        if only_files is not None and path.name not in only_files:
            continue  # controlled selection: unlisted files are not read
        filename = path.name
        entry = {"filename": filename, "status": "rejected"}

        ext = path.suffix.lower()
        if ext not in allowed_extensions:
            entry["reason"] = f"unsupported extension '{ext}'"
            entries.append(entry)
            continue
        size = path.stat().st_size
        if size > max_file_size:
            entry["reason"] = f"file too large ({size} > {max_file_size} bytes)"
            entries.append(entry)
            continue

        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        doc_id = _doc_id_for(sha)

        if sha in manifest:
            entry.update(status="duplicate", sha256=sha,
                        doc_id=manifest[sha]["doc_id"],
                        page_count=manifest[sha]["page_count"])
            entries.append(entry)
            continue

        try:
            pages = _extract_pages(data)
        except Exception as e:  # pypdf PdfReadError / ValueError
            entry.update(status="error", sha256=sha, error=str(e)[:200])
            entries.append(entry)
            continue

        record = {
            "doc_id": doc_id,
            "subject_code": subject_code,
            "subject_name": subject_name,
            "filename": filename,
            "sha256": sha,
            "page_count": len(pages),
            "pages": pages,  # per-page extracted text (page i = index i)
        }
        docs_dir.mkdir(parents=True, exist_ok=True)
        tmp = docs_dir / f"{doc_id}.json"
        tmp = tmp.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(docs_dir / f"{doc_id}.json")
        manifest[sha] = {"doc_id": doc_id, "page_count": len(pages)}
        _save_manifest(manifest_path, manifest)
        changed = True
        entry.update(status="ok", sha256=sha, doc_id=doc_id,
                    page_count=len(pages))
        entries.append(entry)

    return {"files": entries, "changed": changed}
