"""Mark 5.12 Phase 4 — controlled CT601-N corpus import into the live store.

Two import_documents calls (corpus root + ARTIFICIAL INTELLIGENCE/) sharing
one persistent docstore, each restricted to its allowlist (IMPORT_SET.json)
so irrelevant material is excluded by policy, not by luck. Chunks are
upserted into the live NoteStore (existing notes are never deleted).
Re-running is deterministic: manifest dedup makes re-imports "duplicate"
and upsert_note is a no-op for existing chunk ids.

Outputs: evaluations/mark5_12/IMPORT_RESULT.json (the exact indexed docs,
dedup + determinism + user-note-survival evidence).
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from src.chunking import chunk_document  # noqa: E402
from src.document_ingest import import_documents  # noqa: E402
from src.study_assistant import NoteStore  # noqa: E402

IMPORT_ROOT = ROOT / "data" / "import" / "CT601-N"
NOTES_DIR = Path.home() / ".ryukai" / "notes"
DOCS_DIR = Path.home() / ".ryukai" / "docstore"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_calls(allow: dict):
    sub = allow["sub_directory_name"]
    return [
        (IMPORT_ROOT,
         {f["filename"] for f in allow["top_level"]},
         {"max_file_size": allow.get("top_max_file_size", 10 * 1000 * 1000)},
         "corpus root"),
        (IMPORT_ROOT / sub,
         {f["filename"] for f in allow["sub_directory"]},
         {"max_file_size": allow["raised_cap_bytes"]},  # All.pdf needs 11 MB
         sub),
    ]


def main():
    allow = json.loads((HERE / "IMPORT_SET.json").read_text(encoding="utf-8"))
    baseline = json.loads((HERE / "NOTES_BASELINE.json").read_text(encoding="utf-8"))
    calls = make_calls(allow)

    # ---- pass 1: import + chunk + upsert into the live store ----
    store = NoteStore(NOTES_DIR)
    results, indexed, n_chunks, n_dup_pairs = [], [], 0, 0
    for imp_dir, only_files, kw, label in calls:
        r = import_documents(imp_dir, DOCS_DIR,
                             subject_code=allow["subject_code"],
                             subject_name=allow["subject_name"],
                             only_files=only_files, **kw)
        results.append({"dir": label, "files": r["files"], "changed": r["changed"]})
        for e in r["files"]:
            if e["status"] not in ("ok", "duplicate"):
                continue  # errors/rejections are reported, never chunked
            if e["status"] == "duplicate":
                n_dup_pairs += 1
            rec = json.loads((DOCS_DIR / "docs" / f"{e['doc_id']}.json")
                            .read_text(encoding="utf-8"))
            chunks = chunk_document(rec)
            for c in chunks:
                store.upsert_note({
                    "id": c["chunk_id"],
                    "title": f"[{c['subject_code']}] {c['section'] or c['source_filename']} p{c['page_start']}",
                    "content": c["text"],
                    "tags": [c["subject_code"]],
                    "source": "document",
                    "doc": {"doc_id": c["doc_id"], "filename": c["source_filename"],
                             "subject_code": c["subject_code"],
                             "page_start": c["page_start"], "page_end": c["page_end"],
                             "section": c["section"], "sha256": c["sha256"]},
                })
                n_chunks += 1
            indexed.append({"dir": label, "doc_id": e["doc_id"], "filename": e["filename"],
                            "sha256": e["sha256"][:16], "status": e["status"],
                            "page_count": rec["page_count"], "chunk_count": len(chunks)})

    # ---- user notes must survive (baseline locked before pass 1) ----
    idx = json.loads((NOTES_DIR / "index.json").read_text(encoding="utf-8"))
    user_ids = sorted(e["id"] for e in idx if not e["id"].startswith("ch-"))
    doc_ids = sorted(e["id"] for e in idx if e["id"].startswith("ch-"))
    user_survived = user_ids == baseline["user_ids"]

    # ---- pass 2: re-import + re-upsert, everything must be a no-op ----
    h_index = sha256_file(NOTES_DIR / "index.json")
    h_manifest = sha256_file(DOCS_DIR / "manifest.json")
    for imp_dir, only_files, kw, _ in calls:
        r = import_documents(imp_dir, DOCS_DIR,
                             subject_code=allow["subject_code"],
                             subject_name=allow["subject_name"],
                             only_files=only_files, **kw)
        bad = [(f["filename"], f["status"]) for f in r["files"]]
        assert all(f["status"] == "duplicate" for f in r["files"]), \
            f"re-import not idempotent (changed={r['changed']}): {bad}"
        assert not r["changed"]
    for imp_dir, only_files, kw, _ in calls:
        for e in import_documents(imp_dir, DOCS_DIR,
                                   subject_code=allow["subject_code"],
                                   subject_name=allow["subject_name"],
                                   only_files=only_files, **kw)["files"]:
            doc_id = e["doc_id"]
            rec = json.loads((DOCS_DIR / "docs" / f"{doc_id}.json")
                             .read_text(encoding="utf-8"))
            for c in chunk_document(rec):
                store.upsert_note({
                    "id": c["chunk_id"],
                    "title": f"[{c['subject_code']}] {c['section'] or c['source_filename']} p{c['page_start']}",
                    "content": c["text"],
                    "tags": [c["subject_code"]],
                    "source": "document",
                    "doc": {"doc_id": c["doc_id"], "filename": c["source_filename"],
                             "subject_code": c["subject_code"],
                             "page_start": c["page_start"], "page_end": c["page_end"],
                             "section": c["section"], "sha256": c["sha256"]},
                })
    h_index2 = sha256_file(NOTES_DIR / "index.json")
    h_manifest2 = sha256_file(DOCS_DIR / "manifest.json")
    deterministic = h_index == h_index2 and h_manifest == h_manifest2

    report = {
        "import_calls": results,
        "indexed_docs": indexed,
        "n_unique_docs": len({i["doc_id"] for i in indexed}),
        "n_chunks_upserted": n_chunks,
        "cross_level_duplicate_entries": n_dup_pairs,
        "extraction_errors": [f for c in results for f in c["files"] if f["status"] == "error"],
        "rejected_files": [f for c in results for f in c["files"] if f["status"] == "rejected"],
        "user_notes": {"baseline_count": baseline["n_user_entries"],
                        "after_count": len(user_ids),
                        "ids_unchanged": user_survived},
        "document_note_count": len(doc_ids),
        "determinism": {"reimport_all_duplicate": True,
                        "index_hash_before": h_index[:16], "index_hash_after": h_index2[:16],
                        "manifest_hash_before": h_manifest[:16],
                        "manifest_hash_after": h_manifest2[:16],
                        "unchanged": deterministic},
    }
    out = HERE / "IMPORT_RESULT.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"indexed docs (unique): {report['n_unique_docs']}  chunks upserted: {n_chunks}")
    print(f"cross-level duplicate entries: {n_dup_pairs}")
    print(f"user notes: {report['user_notes']}")
    print(f"deterministic re-ingestion: {deterministic}")
    print(f"errors: {len(report['extraction_errors'])}  rejected: {len(report['rejected_files'])}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
