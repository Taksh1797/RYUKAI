"""Mark 5.12 Phase 1 — read-only corpus inventory.

Walks a source directory (default: data/import/CT601-N), records relative path,
size, SHA-256, and type for every file; for PDFs records pypdf page count,
encryption flag and extractable text volume. No OCR. No execution of any file.
No source file is modified. Writes inventory.json + AUDIT.md to an output dir
that must live outside the source directory.

Usage: python -I -X utf8 inventory.py <source_dir> <out_dir>
"""

import hashlib
import json
import re
import sys
from pathlib import Path

EXT_TYPE = {
    ".pdf": "pdf", ".ppt": "ppt", ".pptx": "pptx",
    ".doc": "doc", ".docx": "docx", ".ipynb": "notebook",
    ".html": "html", ".htm": "html",
    ".jpg": "image", ".jpeg": "image", ".png": "image",
    ".zip": "archive", ".exe": "executable", ".md": "markdown",
    ".txt": "text",
}

# (keyword in lowercased filename, tag) — order matters, first match wins
HINTS = [
    ("ct601", "syllabus"), ("syllabus", "syllabus"),
    ("question bank", "question-bank"), ("question_bank", "question-bank"),
    ("questionbank", "question-bank"), ("kb.pdf", "question-bank"),
    ("mid sem", "exam-paper"), ("mid-sem", "exam-paper"),
    ("mid papers", "exam-paper"), ("midpapers", "exam-paper"),
    ("final paper", "exam-paper"), ("fampaper", "exam-paper"),
    ("famlpaper", "exam-paper"), ("mid+final", "exam-paper"),
    ("mid final", "exam-paper"),
    ("practical", "lab"), ("prac", "lab"), ("lab", "lab"),
    ("prolog", "prolog"), ("ontology", "reference"), ("rdf", "reference"),
    ("rich", "book"), ("knight", "book"),
    ("chapter", "unit-notes"), ("ch(", "unit-notes"), ("ch-", "unit-notes"),
    ("unit-", "unit-notes"), ("unit_", "unit-notes"), (" unit ", "unit-notes"),
    ("unit", "unit-notes"), ("lecture", "lecture"),
    ("adversarial", "topic"), ("heuristic", "topic"), ("hill", "topic"),
    ("tic tac", "project"), ("project", "project"),
    ("notes", "unit-notes"), ("notes ", "unit-notes"),
]

UNIT_RE = re.compile(r"(?:unit|chapter|ch\.?|chap)\.?\s*-?_?\s*(\d+)", re.I)


def hint(name: str) -> str:
    n = name.lower()
    tags = []
    for kw, tag in HINTS:
        if kw in n and tag not in tags:
            tags.append(tag)
    m = UNIT_RE.search(n)
    if m:
        tags.append(f"unit{m.group(1)}")
    return ", ".join(tags)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pdf_info(p: Path, cap_bytes=20_000_000, sample_pages=10) -> dict:
    """Read-only pypdf probe. No OCR, no execution."""
    from pypdf import PdfReader
    try:
        r = PdfReader(str(p))
        size = p.stat().st_size
        pages = len(r.pages)
        encrypted = bool(r.is_encrypted)
        if size <= cap_bytes:
            chars = sum(len(pg.extract_text() or "") for pg in r.pages)
            first = len((r.pages[0].extract_text() or "") if pages else "")
            sampled = False
        else:
            chars = 0
            first = 0
            for i, pg in enumerate(r.pages):
                if i >= sample_pages:
                    break
                t = pg.extract_text() or ""
                chars += len(t)
                if i == 0:
                    first = len(t)
            sampled = True
        return {"status": "ok", "page_count": pages, "encrypted": encrypted,
                "extract_chars": chars, "first_page_chars": first,
                "sampled": sampled}
    except Exception as e:
        return {"status": "error", "error": f"{type(e).__name__}: {e}"}


def main() -> None:
    src = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)

    files = []
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        rec = {
            "rel_path": p.relative_to(src).as_posix(),
            "size": p.stat().st_size,
            "sha256": sha256_file(p),
            "type": EXT_TYPE.get(p.suffix.lower(), "other"),
            "hint": hint(p.name),
        }
        if rec["type"] == "pdf":
            rec["pdf"] = pdf_info(p)
        if rec["size"] == 0:
            rec["flags"] = ["empty"]
        if p.name.startswith("~$"):
            rec["flags"] = rec.get("flags", []) + ["office-lock-file"]
        files.append(rec)

    dup_groups = {}
    for f in files:
        dup_groups.setdefault(f["sha256"], []).append(f["rel_path"])

    # AUDIT.md — machine table
    lines = [
        "# Mark 5.12 Phase 1 — CT601-N corpus audit (machine-generated)",
        "",
        f"Source: `{src}` (read-only; nothing modified, moved, or executed)",
        "",
        "## Summary",
        "",
        f"- Files: {len(files)}; total {sum(f['size'] for f in files)/1e6:.1f} MB",
        f"- Duplicate hash groups: {sum(1 for v in dup_groups.values() if len(v) > 1)}",
        f"- PDFs: {sum(1 for f in files if f['type']=='pdf')}; "
        f"extraction ok: {sum(1 for f in files if f.get('pdf',{}).get('status')=='ok')}, "
        f"errors: {sum(1 for f in files if f.get('pdf',{}).get('status')=='error')}, "
        f"encrypted: {sum(1 for f in files if f.get('pdf',{}).get('encrypted'))}",
        f"- Total PDF pages: {sum(f['pdf'].get('page_count',0) for f in files if f.get('pdf',{}).get('status')=='ok')}",
        "- Non-ingestable types (allowlist is .pdf only): "
        + ", ".join(t for t in sorted({f['type'] for f in files if f['type']!='pdf'}))
        + "; .exe is never executed.",
        "",
        "## Files",
        "",
        "| rel_path | size | type | sha256[:12] | pages | extract chars | hint | flags |",
        "|---|---:|---|---|---:|---:|---|---|",
    ]
    for f in files:
        pdf = f.get("pdf")
        pages = pdf.get("page_count", "") if pdf else ""
        chars = pdf.get("extract_chars", "") if pdf else ""
        if pdf and pdf["status"] == "error":
            pages = "ERR"
            chars = f.get("pdf", {}).get("error", "")[:60]
        flags = list(f.get("flags", []))
        if pdf and pdf["status"] == "ok" and not pdf["sampled"] and pages and \
                chars and int(chars) < 20 * int(pages):
            flags.append("likely-scanned")
        lines.append(f"| {f['rel_path']} | {f['size']:,} | {f['type']} | "
                     f"{f['sha256'][:12]} | {pages} | {chars} | {f['hint']} | "
                     f"{' '.join(flags)} |")
    lines += ["", "## Duplicate groups (same SHA-256)", ""]
    for sha, paths in sorted(dup_groups.items(), key=lambda kv: -len(kv[1])):
        if len(paths) > 1:
            lines.append(f"- `{sha[:16]}…`: " + " , ".join(f"`{p}`" for p in paths))
    if not any(len(v) > 1 for v in dup_groups.values()):
        lines.append("- none")
    (out / "AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "inventory.json").write_text(json.dumps(files, indent=1), encoding="utf-8")
    print(f"{len(files)} files → {out/'inventory.json'} + {out/'AUDIT.md'}")


if __name__ == "__main__":
    main()
