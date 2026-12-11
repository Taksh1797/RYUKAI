"""Phase 3.6.3 — controlled retrieval scope experiment. Evaluation-only.

Three modes, same 34 questions, production scoring, no production changes:

  A  Production NoteStore.search(query) unchanged (global, 6,707 entries).
  B  Production search on a SCOPED index: the four approved CT601-N chunk
     note ids only (1,961 chunks). TF-IDF IDF is recomputed over the scoped
     universe — the only change is candidate scope; threshold (0.1),
     tokenization, per-doc cap (2), and K (5) are production constants.
  C  Global corpus; ranking key becomes score_a + W*max_tf_informative for
     CT601-N chunks, W = 0.5 (one declared constant, provenance only —
     content-unrelated). Threshold is applied to score_a (production
     behavior), so provenance never admits a chunk the production threshold
     would have excluded. Original TF-IDF scores stay visible (score_a).
     The substring fallback is unmodified (no boost; no eval query hits it).

Read-only: never writes to ~/.ryukai or docstore. Repro:
    python -I evaluations/mark5_15_kb/phase3_6_3/run_experiment.py
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from src.study_assistant import NoteStore, RETRIEVAL_TOP_K, RETRIEVAL_THRESHOLD  # noqa: E402

NOTES_DIR = Path.home() / ".ryukai" / "notes"

DOC2SRC = {
    "doc-9de2dba4242da78e": "SRC-CT601-046",
    "doc-fd9bdd1401a77d94": "SRC-CT601-047",
    "doc-a1ad598f66c898d0": "SRC-CT601-052",
    "doc-e141686cdf4e9fe7": "SRC-CT601-057",
}
OUR_DOC_IDS = set(DOC2SRC)
OUR_PREFIXES = [f"ch-{d[4:]}" for d in DOC2SRC]
W_PROV = 0.5  # Mode C single declared constant


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _expand(pg: str):
    if "-" in pg:
        a, b = pg.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(pg)]


def parse_expected_pages(spec, default_src):
    out = {}
    for item in spec:
        if isinstance(item, str) and ":" in item:
            src, pg = item.split(":", 1)
            out[src] = out.get(src, []) + _expand(pg)
        else:
            out[default_src] = out.get(default_src, []) + [int(item)]
    return out


class ScopedStore(NoteStore):
    """Mode B: production search with the candidate index scoped to the
    four approved CT601-N chunk note ids. Nothing else differs."""

    def __init__(self, notes_dir, prefixes):
        super().__init__(notes_dir)
        self._index = [e for e in self._index
                       if any(e["id"].startswith(p) for p in prefixes)]


class ProvenanceStore(NoteStore):
    """Mode C: global TF-IDF, ranking key score_a + W*max_tf_informative for
    CT601-N chunks. Duplicates production _search_tfidf scoring (threshold
    on score_a, no context folding — the eval passes context=None) with one
    ranking-key change; per-doc cap/top-K via production helpers."""

    def search(self, query, context=None):
        if not query or not query.strip():
            return []
        query_terms = self._tokenize(query)
        if query_terms:
            informative = [t for t in query_terms if t not in self.GENERIC]
            if not informative:
                return []
            notes = []
            for idx_entry in self._index:
                note = self.get(idx_entry["id"])
                if note:
                    notes.append(note)
            N = len(notes)
            idf = {}
            for term in informative:
                df = sum(1 for n in notes if term in self._tokenize(
                    n["title"] + " " + n["content"] + " " + " ".join(n["tags"])))
                idf[term] = (N / df) ** 0.5 if df > 0 else 0.0
            results = []
            for note in notes:
                note_terms = self._tokenize(
                    note["title"] + " " + note["content"] + " " + " ".join(note["tags"]))
                tf = {t: note_terms.count(t) for t in informative}
                score_a = sum(tf.get(t, 0) * idf.get(t, 0.0) for t in informative)
                if score_a < RETRIEVAL_THRESHOLD:
                    continue
                matched = [t for t in informative if tf.get(t, 0) > 0]
                if not matched:
                    continue
                did = (note.get("doc") or {}).get("doc_id")
                prov = 0.0
                if did in OUR_DOC_IDS:
                    prov = W_PROV * max((note_terms.count(t) for t in informative), default=0)
                row = {
                    "id": note["id"], "title": note["title"],
                    "content": note["content"], "tags": note["tags"],
                    "created": note["created"],
                    "score": round(score_a + prov, 4),
                    "score_a": round(score_a, 4),
                    "prov_adjust": round(prov, 4),
                    "matched_terms": matched,
                }
                if "doc" in note:
                    row["doc"] = note["doc"]
                results.append(row)
            results.sort(key=lambda x: x["score"], reverse=True)
            return self._cap_documents(results[:RETRIEVAL_TOP_K])
        return self._search_substring(query)


def shape_rows(store_rows, extra_fields=()):
    row_recs = []
    for rank, r in enumerate(store_rows, 1):
        doc = r.get("doc")
        doc_id = doc.get("doc_id") if doc else None
        if doc_id and doc_id in DOC2SRC:
            source = DOC2SRC[doc_id]
        elif doc_id:
            source = "other_document"
        else:
            source = "user_note" if not r["id"].startswith("ch-") else "chunk_no_doc"
        rec = {
            "rank": rank,
            "note_id": r["id"],
            "source": source,
            "doc_id": doc_id,
            "page_start": doc.get("page_start") if doc else None,
            "page_end": doc.get("page_end") if doc else None,
            "score": r.get("score"),
            "matched_terms": r.get("matched_terms", []),
            "title": r.get("title", ""),
            "snippet": (r.get("content") or "")[:240],
        }
        for f in extra_fields:
            rec[f] = r.get(f)
        row_recs.append(rec)
    return row_recs


def main():
    qs = json.loads((HERE.parent / "phase3_6_2" / "QUESTION_SET.json").read_text(encoding="utf-8"))
    index_sha_before = sha256(NOTES_DIR / "index.json")

    global_store = NoteStore(NOTES_DIR)
    scoped_store = ScopedStore(NOTES_DIR, OUR_PREFIXES)
    prov_store = ProvenanceStore(NOTES_DIR)
    assert len(global_store.list()) == 6707, len(global_store.list())
    assert len(scoped_store.list()) == 1961, len(scoped_store.list())

    out = {"A": [], "B": [], "C": []}
    for q in qs["questions"]:
        default_src = q["expected_source"][0] if q["expected_source"] else None
        exp_pages = parse_expected_pages(q["expected_pages"], default_src) if q["expected_pages"] else {}
        common = {
            "question_id": q["question_id"],
            "category": q["category"],
            "answerability": q["answerability"],
            "query": q["question"],
            "expected_source": q["expected_source"],
            "expected_pages": exp_pages,
        }
        for mode, store, extra in (("A", global_store, ()),
                                   ("B", scoped_store, ()),
                                   ("C", prov_store, ("score_a", "prov_adjust"))):
            rows = shape_rows(store.search(q["question"]), extra)
            entry = dict(common)
            entry.update({
                "rows": rows,
                "n_rows": len(rows),
                "top1_source": rows[0]["source"] if rows else None,
                "expected_pages_hit": {
                    src: [p for p in pages if any(
                        r["source"] == src and r["page_start"] is not None
                        and r["page_start"] <= p <= r["page_end"] for r in rows)]
                    for src, pages in exp_pages.items()
                },
            })
            out[mode].append(entry)

    # Reproducibility cross-check: Mode A must equal the frozen 3.6.2 raw output.
    frozen = json.loads(
        (HERE.parent / "phase3_6_2" / "PHASE3_6_2_RETRIEVAL_RESULTS.json")
        .read_bytes().decode("utf-8"))["results"]
    mismatches = 0
    for a_entry in out["A"]:
        f_entry = next(e for e in frozen if e["question_id"] == a_entry["question_id"])
        if len(a_entry["rows"]) != len(f_entry["rows"]):
            mismatches += 1
            continue
        for ra, rf in zip(a_entry["rows"], f_entry["rows"]):
            if (ra["note_id"], ra["score"], ra["source"]) != (rf["note_id"], rf["score"], rf["source"]):
                mismatches += 1
                break

    index_sha_after = sha256(NOTES_DIR / "index.json")
    result = {
        "phase": "3.6.3",
        "date": "2026-12-11",
        "params": {
            "top_k": RETRIEVAL_TOP_K, "threshold": RETRIEVAL_THRESHOLD,
            "per_doc_cap": 2, "mode_c_w_prov": W_PROV,
            "mode_b_universe_chunks": len(scoped_store.list()),
            "mode_b_note": ("Scoped index = the four approved CT601-N chunk note ids; "
                             "TF-IDF IDF recomputed over the scoped universe; threshold/"
                             "tokenization/cap/K are production constants, unchanged."),
            "mode_c_note": ("Global corpus; ranking key score_a + 0.5*max_tf_informative "
                            "for CT601-N chunks only; threshold on score_a (production "
                            "behavior); substring fallback unboosted (no eval query hits it)."),
        },
        "notes_indexed": len(global_store.list()),
        "index_sha_before": index_sha_before,
        "index_sha_after": index_sha_after,
        "read_only": index_sha_before == index_sha_after,
        "reproducibility": {
            "mode_a_rows_checked": len(out["A"]),
            "mismatches_vs_phase3_6_2": mismatches,
        },
        "results": out,
    }
    out_path = HERE / "RAW_MODE_RESULTS.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"wrote {out_path}")
    print("read_only:", result["read_only"],
          "| A-vs-3.6.2 mismatches:", mismatches)
    for mode in "ABC":
        slots = sum(e["n_rows"] for e in out[mode])
        short = sum(1 for e in out[mode] if e["n_rows"] < 5)
        print(f"mode {mode}: slots={slots}  questions_with_<5_rows={short}")

    # Compact review dump for relevance judging of B/C rows.
    lines = []
    for mode in ("B", "C"):
        for e in out[mode]:
            lines.append(f'=== {e["question_id"]} mode {mode} ({e["category"]}, {e["answerability"]})')
            for r in e["rows"]:
                mark = "O" if r["source"] in DOC2SRC.values() else "-"
                lines.append(
                    f'  [{mode}{r["rank"]}{mark}] {r["note_id"]} {r["source"]:<16} '
                    f'p{r["page_start"]}'
                    + (f'-{r["page_end"]}' if r["page_end"] and r["page_end"] != r["page_start"] else "")
                    + f' sc={r["score"]}'
                    + (f' (a={r["score_a"]},prov={r["prov_adjust"]})' if "score_a" in r else "")
                    + f'  "{r["snippet"][:150].strip()}"')
    (HERE / "_review_dump.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {HERE / '_review_dump.txt'} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
