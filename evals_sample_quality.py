"""Mark 5.12 Phase 3 — pre-index extraction/chunking quality sample.

Runs the REAL pipeline (import_documents + chunk_document, as the Phase-4
driver will) on a handful of representative PDFs and prints, per file:
import status, page count, chunk count, section detection, and a first-chunk
excerpt + provenance block. Confirms chunk output shape before full import.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))
from src.chunking import chunk_document  # noqa: E402
from src.document_ingest import import_documents  # noqa: E402

SUB = "ARTIFICIAL INTELLIGENCE"

# (import_dir_rel, filename, call_kwargs) — one import_documents call per
# top-level dir, exactly as Phase 4 will do; shared store dir exercises the
# cross-call manifest dedup.
CALLS = [
    ("", "CT601-N Artificial Intelligence.pdf", {}),  # top-level syllabus
    (SUB, "chapter-1-what-is-ai.pdf", {}),
    (SUB, "Unit 3.pdf", {}),
    (SUB, "LPNchapter5.pdf", {}),
    (SUB, "min ma, alpha beta.pdf", {}),
    (SUB, "All.pdf", {"max_file_size": 11 * 1000 * 1000}),  # raised cap
    (SUB, "AI_darshan.pdf", {}),  # empty user-password -> Phase-3 fix
]


def imp_dir(root: Path, rel: str) -> Path:
    base = root / "data" / "import" / "CT601-N"
    return base / rel if rel else base


with tempfile.TemporaryDirectory() as td:
    store = Path(td) / "docstore"
    for rel, fname, kwargs in CALLS:
        r = import_documents(imp_dir(ROOT, rel), store, only_files={fname},
                             subject_code="CT601-N",
                             subject_name="Artificial Intelligence", **kwargs)
        e = r["files"][0]
        line = f"{fname:<38} status={e['status']:<8}"
        if e["status"] not in ("ok", "duplicate"):
            print(f"{line} REASON={e.get('reason','')[:60]} err={e.get('error','')[:60]}")
            continue
        rec = json.loads((store / "docs" / f"{e['doc_id']}.json")
                        .read_text(encoding="utf-8"))
        chunks = chunk_document(rec)
        pages = sorted({c["page_start"] for c in chunks})
        total_chars = sum(len(c["text"]) for c in chunks)
        n_secs = len({c["section"] for c in chunks if c["section"]})
        print(f"{line} pages={rec['page_count']} chunks={len(chunks)} "
              f"char_sum={total_chars} pages_with_chunks={len(pages)}/{rec['page_count']} "
              f"sections={n_secs}")
        c0 = chunks[0]
        print(f"    first: {c0['chunk_id']!r} p{c0['page_start']}-{c0['page_end']} "
              f"section={c0['section']!r}")
        print(f"    excerpt: {c0['text'][:100]!r}")
    print("\n== dedup cross-check: re-import each, expect duplicate ==")
    for rel, fname, kwargs in CALLS:
        r = import_documents(imp_dir(ROOT, rel), store, only_files={fname},
                             subject_code="CT601-N",
                             subject_name="Artificial Intelligence", **kwargs)
        print(f"  {fname:<38} re-import -> {r['files'][0]['status']}")
