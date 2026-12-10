"""Mark 5.11 Phase 3 — deterministic chunking with full provenance.

Splits an ingested document record (from src/document_ingest) into
retrieval chunks at natural boundaries: page, then paragraph, then
sentence, then a hard cut only as a last resort. Every chunk carries
the full provenance block required by the spec. Chunk IDs are stable
(content + page + position derived), so re-ingestion is deterministic.

Chunks are sized to fit NoteStore's content limit (5000 chars).
"""
import re

CHUNK_MAX_CHARS = 5000  # must equal NoteStore's MAX_NOTE_CONTENT_LEN

_SECTION = re.compile(r"^(UNIT|SECTION|CHAPTER|TOPIC)\s+\d+", re.IGNORECASE)


def _section_of(text: str):
    """Heading of the first paragraph, if it looks like one; else None."""
    first = text.strip().splitlines()[0].strip()
    return first if _SECTION.match(first) else None


def _split_piece(text: str):
    """Yield pieces of `text` each <= CHUNK_MAX_CHARS.

    Unit order: paragraph (blank-line separated) -> sentence -> hard cut.
    """
    pieces = []
    for block in re.split(r"\n\s*\n", text):
        para = re.sub(r"\s+", " ", " ".join(
            line.strip() for line in block.splitlines() if line.strip())).strip()
        if not para:
            continue
        if len(para) <= CHUNK_MAX_CHARS:
            pieces.append(para)
            continue
        # One long paragraph: pack whole sentences first.
        cur = ""
        for sent in re.split(r"(?<=[.!?])\s+", para):
            sent = sent.strip()
            if not sent:
                continue
            if cur and len(cur) + 1 + len(sent) > CHUNK_MAX_CHARS:
                pieces.append(cur)
                cur = sent
            else:
                cur = (cur + " " + sent).strip()
        if len(cur) > CHUNK_MAX_CHARS:  # a single monster sentence
            for i in range(0, len(cur), CHUNK_MAX_CHARS):
                pieces.append(cur[i:i + CHUNK_MAX_CHARS])
        elif cur:
            pieces.append(cur)
    return pieces


def chunk_document(record: dict) -> list:
    """Chunk one doc record. Empty/degenerate pages are skipped (and thus
    absent from the result set — detection, not silent empty content)."""
    doc_id = record["doc_id"]
    chunks = []
    for page_no, raw in enumerate(record.get("pages") or [], start=1):
        text = (raw or "").strip()
        if not text:
            continue
        section = _section_of(text)
        for seq, piece in enumerate(_split_piece(text), start=1):
            chunks.append({
                "chunk_id": f"ch-{doc_id[4:]}-p{page_no:02d}-{seq:02d}",
                "subject_code": record["subject_code"],
                "subject_name": record["subject_name"],
                "source_filename": record["filename"],
                "doc_id": doc_id,
                "sha256": record["sha256"],
                "page_start": page_no,
                "page_end": page_no,
                "section": section,
                "text": piece,
            })
    return chunks
