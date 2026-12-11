# Phase 3.6.4 — Phase 0: corpus accounting and integrity. Read-only.
# Classifies all index entries into lanes S (CT601-N chunks), W (other doc
# chunks), P (user-created personal notes) using metadata fields only:
#   S: note file has doc.doc_id in the four verified CT601-N docs
#       (doc.subject_code == 'CT601-N'), filename ch-*
#   P: note file has NO 'doc' field (uuid filename)
#   W: everything else (doc field present, doc_id outside the four)
# Writes CORPUS_ACCOUNTING.json. No production or notes writes.
import json, sys, io, hashlib
from pathlib import Path
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
BASE = Path(__file__).resolve().parent
NOTES = Path.home() / ".ryukai" / "notes"
OUR_DOCS = {"doc-9de2dba4242da78e", "doc-fd9bdd1401a77d94",
            "doc-a1ad598f66c898d0", "doc-e141686cdf4e9fe7"}

def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

idx = json.loads((NOTES / "index.json").read_bytes().decode("utf-8"))
files = {}
for f in NOTES.iterdir():
    if f.suffix == ".json" and f.name != "index.json":
        d = json.loads(f.read_bytes().decode("utf-8"))
        files[d["id"]] = f.name

index_sha = sha256(NOTES / "index.json")
by_lane = {"S": [], "W": [], "P": []}
unclassified = []
per_doc_counts = Counter()
p_fields = Counter()
p_sources = Counter()
w_nonch_files = 0
p_ch_files = 0

for e in idx:
    fn = files.get(e["id"])
    d = json.loads((NOTES / fn).read_bytes().decode("utf-8")) if fn else {}
    doc = d.get("doc")
    if doc and doc.get("doc_id") in OUR_DOCS:
        lane = "S"
        per_doc_counts[doc["doc_id"]] += 1
        if doc.get("subject_code") != "CT601-N":
            unclassified.append({"id": e["id"], "reason": "CT601-N doc but subject_code mismatch"})
    elif doc:
        lane = "W"
        if not fn.startswith("ch-"):
            w_nonch_files += 1
    else:
        lane = "P"
        p_fields.update(d.keys())
        p_sources[d.get("source")] += 1
        if fn.startswith("ch-"):
            p_ch_files += 1
    by_lane[lane].append(e["id"])

out = {
    "index_sha256": index_sha,
    "total_index_entries": len(idx),
    "note_files_total": len(files),
    "index_ids_missing_file": len({e["id"] for e in idx} - set(files)),
    "file_ids_missing_index": len(set(files) - {e["id"] for e in idx}),
    "lanes": {k: len(v) for k, v in by_lane.items()},
    "hypothesis_check": {
        "S_expected_1961": len(by_lane["S"]),
        "W_expected_4677": len(by_lane["W"]),
        "P_expected_69": len(by_lane["P"]),
        "total_expected_6707": len(idx),
        "satisfied": len(by_lane["S"]) == 1961 and len(by_lane["W"]) == 4677
                    and len(by_lane["P"]) == 69 and len(idx) == 6707,
    },
    "lane_s_doc_counts": dict(per_doc_counts),
    "lane_s_verified_docs": sorted(OUR_DOCS),
    "lane_p_metadata": {
        "note_file_fields": dict(p_fields),
        "source_field_values": dict(p_sources),
        "stored_as_uuid_files": len(by_lane["P"]) - p_ch_files,
        "stored_as_ch_files": p_ch_files,
        "reliably_identified": all(k not in p_fields for k in ("doc",))
                                  and p_ch_files == 0,
    },
    "lane_w_metadata": {"stored_as_non_ch_files": w_nonch_files},
    "classification_fields": {
        "S": "note file 'doc' object: doc_id in verified CT601-N set AND subject_code == 'CT601-N'",
        "W": "note file 'doc' object present, doc_id outside the verified CT601-N set",
        "P": "note file has NO 'doc' object (uuid filename)",
    },
    "unclassified_records": unclassified,
    "lane_ids": {k: sorted(v) for k, v in by_lane.items()},
}
(BASE / "CORPUS_ACCOUNTING.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

print(f"total index entries: {len(idx)}")
print("lanes:", out["lanes"], "| hypothesis satisfied:", out["hypothesis_check"]["satisfied"])
print("S per doc:", dict(per_doc_counts))
print("P metadata fields:", dict(p_fields), "| P source values:", dict(p_sources), "| P as ch-files:", p_ch_files)
print("W as non-ch files:", w_nonch_files)
print("unclassified:", len(unclassified))
print("index sha:", index_sha[:16])
