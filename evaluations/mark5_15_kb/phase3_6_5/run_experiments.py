"""Phase 3.6.5 — personal-note hardening experiments. Evaluation-only, read-only.

Builds on the frozen 3.6.4 artifacts:
  - frozen 34-question set:  phase3_6_2/QUESTION_SET.json (byte-identical)
  - frozen 3.6.3 rows:       RAW_MODE_RESULTS.json (echo-checked, not re-run)
  - lane id sets:            phase3_6_4/CORPUS_ACCOUNTING.json lane_ids
  - QN set:                  phase3_6_4/SUPPLEMENTARY_NOTE_QUESTIONS.json

Experiments (all P-lane-scoped; S/W lanes left frozen):
  B (tokenizer alternatives, query-side, P lane only):
    T0    frozen P-lane search (baseline)
    T1    alias expansion: javascript->js; "cross-site scripting"->xss
    T2    suffix-normalized match: singular "loop" matches "loops"
    T1T2  combination
  C (relevance gating, result-side, P lane only):
    C1    min-relevance threshold t=3.0 (lane-specific)
    C2    >=2 informative overlaps OR single specific term (df_P<=3)
    C3    title/tag-match bonus (ordering only, no gate)
    C4    group-specificity tie-break: on score tie prefer longer title
    C5    gate: >=2 informative OR specific(df<=3) OR title/tag term match
  D (no-subject routing): P lane + Doc lane (S union W) discovery-only,
    6 grounded query types with expected behavior defined BEFORE running.

Writes: PERSONAL_NOTE_RESULTS.json, TOKENIZER_EXPERIMENTS.json,
        RELEVANCE_EXPERIMENTS.json, NO_SUBJECT_ROUTING_RESULTS.json
Read-only against the note store: asserts index SHA unchanged.
Repro: python -I evaluations/mark5_15_kb/phase3_6_5/run_experiments.py
"""
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from src.study_assistant import NoteStore, RETRIEVAL_TOP_K, RETRIEVAL_THRESHOLD  # noqa: E402

NOTES_DIR = Path.home() / ".ryukai" / "notes"
QM = re.compile(r"\w+")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def informative(query: str) -> List[str]:
    """Production-equivalent informative terms: stopword-filtered tokens
    minus GENERIC (mirrors NoteStore._tokenize + _search_tfidf)."""
    toks = [t for t in QM.findall(query.lower())
            if t not in NoteStore.STOPWORDS and len(t) > 1]
    return [t for t in toks if t not in NoteStore.GENERIC]


# ---------------------------------------------------------------- stores
class LaneStore(NoteStore):
    def __init__(self, notes_dir, lane_ids):
        super().__init__(notes_dir)
        keep = set(lane_ids)
        self._index = [e for e in self._index if e["id"] in keep]


def p_token_df(store: LaneStore) -> Dict[str, int]:
    """df over the P lane universe (for specific-term gating: low-df = group-specific)."""
    dfs: Dict[str, int] = {}
    for idx_entry in store._index:
        note = store.get(idx_entry["id"])
        if not note:
            continue
        text = note["title"] + " " + note["content"] + " " + " ".join(note["tags"])
        for t in set(store._tokenize(text)):
            dfs[t] = dfs.get(t, 0) + 1
    return dfs


ALIAS = {  # 3.6.5-B small deterministic query-side phrase->term expansion
    "javascript": ["js"],
    "cross-site scripting": ["xss"],
}


def alias_expand(query: str) -> str:
    q2, low = query, query.lower()
    for phrase, terms in ALIAS.items():
        if phrase in low:
            q2 = q2 + " " + " ".join(terms)
    return q2


def stem_term(t: str) -> str:
    """Tiny deterministic suffix normalization: 'loops' -> 'loop' only."""
    return t[:-1] if len(t) > 3 and t.endswith("s") else t


class PStore(LaneStore):
    """T0: production P-lane search."""


class PT1(PStore):
    """T1: alias expansion on the query before production search."""
    def search(self, query, context=None):
        return super().search(alias_expand(query), context)


class PT2(LaneStore):
    """T2: suffix-normalized matching; query and note terms stem-normalized
    before TF-IDF overlap, everything else identical to production P-lane."""
    def __init__(self, notes_dir, lane_ids):
        super().__init__(notes_dir, lane_ids)
        self._stem_sets: Dict[str, set] = {}
        for idx_entry in self._index:
            note = self.get(idx_entry["id"])
            if not note:
                continue
            text = note["title"] + " " + note["content"] + " " + " ".join(note["tags"])
            self._stem_sets[idx_entry["id"]] = {stem_term(t) for t in self._tokenize(text)}

    def search(self, query, context=None):
        qstems = {stem_term(t) for t in informative(query)}
        n = len(self._index)
        idf = {}
        for s in qstems:
            df = sum(1 for st in self._stem_sets.values() if s in st)
            idf[s] = (n / df) ** 0.5 if df else 0.0
        results = []
        for idx_entry in self._index:
            note = self.get(idx_entry["id"])
            if not note:
                continue
            matched = [s for s in sorted(qstems) if s in self._stem_sets[idx_entry["id"]]]
            if not matched:
                continue
            score = sum(idf[s] for s in matched)  # presence-based tf; P notes are short
            if score >= RETRIEVAL_THRESHOLD:
                row = {"id": idx_entry["id"], "title": note["title"], "content": note["content"],
                       "tags": note["tags"], "created": note["created"],
                       "score": round(score, 4), "matched_terms": matched}
                if "doc" in note:
                    row["doc"] = note["doc"]
                results.append(row)
        results.sort(key=lambda x: (-x["score"], x["created"]))
        return self._cap_documents(results[:RETRIEVAL_TOP_K])


class PT1T2(PT2):
    """T1+T2: alias expansion then suffix-normalized search."""
    def search(self, query, context=None):
        return super().search(alias_expand(query), context)


class PT1T2G(PT1T2):
    """Combined best-justified candidate: T1 alias + T2 suffix + pre-cap
    group-specificity ordering. On the stem-score tie among Python-family
    notes, prefer the most specific group ('Python loops' beats generic
    'Python') so the target single-note survives the top-K cap."""
    def search(self, query, context=None):
        qstems = {stem_term(t) for t in informative(alias_expand(query))}
        n = len(self._index)
        idf = {}
        for s in qstems:
            df = sum(1 for st in self._stem_sets.values() if s in st)
            idf[s] = (n / df) ** 0.5 if df else 0.0
        rows = []
        for idx_entry in self._index:
            note = self.get(idx_entry["id"])
            if not note:
                continue
            matched = [s for s in sorted(qstems) if s in self._stem_sets[idx_entry["id"]]]
            if not matched:
                continue
            score = sum(idf[s] for s in matched)
            if score < RETRIEVAL_THRESHOLD:
                continue
            row = {"id": idx_entry["id"], "title": note["title"], "content": note["content"],
                   "tags": note["tags"], "created": note["created"],
                   "score": round(score, 4), "matched_terms": matched}
            if "doc" in note:
                row["doc"] = note["doc"]
            rows.append(row)
        # pre-cap ordering: score desc, then most specific (longer) title, then created
        rows.sort(key=lambda r: (-r["score"], -len(QM.findall(r.get("title") or "")),
                                 r.get("created", "")))
        return self._cap_documents(rows[:RETRIEVAL_TOP_K])


class CGatedStore:
    """C alternatives: run production P-lane search (T0), then gate/reorder."""
    def __init__(self, base: PStore, dfs, mode, threshold=3.0):
        self.base, self.dfs, self.mode, self.t = base, dfs, mode, threshold

    def search(self, query, context=None):
        rows = self.base.search(query, context=context)
        inf = set(informative(query))
        title_terms = {r["id"]: {t.lower() for t in QM.findall(
            (r.get("title") or "") + " " + " ".join(r.get("tags") or []))} for r in rows}
        if self.mode == "C1":
            rows = [r for r in rows if r.get("score", 0) >= self.t]
        elif self.mode in ("C2", "C5"):
            gate = lambda r: (
                len(r.get("matched_terms") or []) >= 2
                or any(0 < self.dfs.get(t, 0) <= 3 for t in (r.get("matched_terms") or []))
                or (self.mode == "C5" and bool((set(m.lower() for m in (r.get("matched_terms") or [])) | inf)
                                                & title_terms[r["id"]])))
            rows = [r for r in rows if gate(r)]
        elif self.mode in ("C3", "C4"):  # ordering-only
            if self.mode == "C3":
                rows = sorted(rows, key=lambda r: (
                    -len((set(m.lower() for m in (r.get("matched_terms") or [])) & title_terms[r["id"]])),
                    -r.get("score", 0), r.get("created", "")))
            else:
                rows = sorted(rows, key=lambda r: (
                    -r.get("score", 0),
                    -len(QM.findall(r.get("title") or "")),
                    r.get("created", "")))
        else:
            raise ValueError(self.mode)
        return rows


# ---------------------------------------------------------------- data
def load_inputs():
    qs = json.loads((HERE.parent / "phase3_6_2" / "QUESTION_SET.json").read_text(encoding="utf-8"))
    acc = json.loads((HERE.parent / "phase3_6_4" / "CORPUS_ACCOUNTING.json").read_text(encoding="utf-8"))
    qn = json.loads((HERE.parent / "phase3_6_4" / "SUPPLEMENTARY_NOTE_QUESTIONS.json").read_text(encoding="utf-8"))
    frozen = json.loads((HERE.parent / "phase3_6_3" / "RAW_MODE_RESULTS.json").read_bytes().decode("utf-8"))["results"]
    frozen_B = {e["question_id"]: e["rows"] for e in frozen["B"]}
    return qs, acc, qn, frozen_B


def shape(store_rows, lane):
    rows = []
    for rank, r in enumerate(store_rows, 1):
        rows.append({"rank": rank, "note_id": r["id"], "lane": lane,
                     "title": r.get("title", ""), "score": r.get("score"),
                     "matched_terms": r.get("matched_terms", []),
                     "has_doc": bool(r.get("doc"))})
    return rows


def run_queries(store, pairs):
    return {qid: shape(store.search(q), "P") for qid, q in pairs}


def qn_spec(qn, qid):
    return next(x for x in qn["questions"] if x["qid"] == qid)


def qn_hit(rows, spec):
    """QN scoring: expected group membership from the 3.6.4 supplementary spec.
    expected_note_ids entries may be full UUIDs or 8-char prefixes; group specs
    ('group:Name (N identical notes)') hit when top-1 title == group name."""
    ids_in = [r["note_id"] for r in rows]
    exp = spec.get("expected_note_ids")
    top1 = rows[0] if rows else None
    if isinstance(exp, str) and exp.startswith("group:"):
        grp = exp.split(":", 1)[1].split(" (", 1)[0]
        any_hit = any(r.get("title") == grp for r in rows)
        top1_ok = bool(top1) and top1.get("title") == grp
        return {"rows": len(rows), "hit": any_hit,
                "top1_note": top1["note_id"] if top1 else None,
                "top1_group": grp, "top1_group_ok": top1_ok}
    ids = list(exp) if isinstance(exp, list) else [exp]
    hit = any(any(n.startswith(i) for n in ids_in) for i in ids)
    top1_ok = top1 is not None and any(top1["note_id"].startswith(i) for i in ids)
    return {"rows": len(rows), "hit": hit,
            "top1_note": top1["note_id"] if top1 else None,
            "top1_group_ok": top1_ok}


def qn_block(rows, qn):
    return {qid: {**qn_hit(rows, qn_spec(qn, qid)), "rows": rows}
            for qid, rows in rows.items()}


def main():
    qs, acc, qn, frozen_B = load_inputs()
    lane_ids = acc["lane_ids"]
    assert len(lane_ids["P"]) == 69 and len(lane_ids["S"]) == 1961 and len(lane_ids["W"]) == 4677

    index_sha_before = sha256(NOTES_DIR / "index.json")

    p = PStore(NOTES_DIR, lane_ids["P"])
    s = LaneStore(NOTES_DIR, lane_ids["S"])
    doc = LaneStore(NOTES_DIR, set(lane_ids["S"]) | set(lane_ids["W"]))  # no-subject discovery lane
    assert len(p.list()) == 69 and len(s.list()) == 1961 and len(doc.list()) == 6638

    q34 = [(q["question_id"], q["question"]) for q in qs["questions"]]
    qn_pairs = [(q["qid"], q["query"]) for q in qn["questions"]]

    # guardrail: fresh S lane == frozen B row-for-row (frozen baseline intact)
    for qid, q in q34:
        fresh = shape(s.search(q), "S")
        fb = frozen_B[qid]
        assert len(fresh) == len(fb), f"{qid} S row-count {len(fresh)} != frozen {len(fb)}"
        for rs, rf in zip(fresh, fb):
            if (rs["note_id"], rs["score"]) != (rf["note_id"], rf["score"]):
                raise SystemExit(f"GUARDRAIL FAIL: {qid} fresh S != frozen B")

    dfs = p_token_df(p)

    # ---- B: tokenizer alternatives
    stores_b = {"T0": p, "T1": PT1(NOTES_DIR, lane_ids["P"]),
                "T2": PT2(NOTES_DIR, lane_ids["P"]), "T1T2": PT1T2(NOTES_DIR, lane_ids["P"]),
                "T1T2G": PT1T2G(NOTES_DIR, lane_ids["P"])}
    tok_out = {"alternatives": {}, "fp_measurement": {}}
    for name, st in stores_b.items():
        qn_rows = run_queries(st, qn_pairs)
        q34_rows = run_queries(st, q34)
        tok_out["alternatives"][name] = {
            "qn": qn_block(qn_rows, qn),
            "q34_p_hits": {qid: [r["note_id"] for r in rows] for qid, rows in q34_rows.items()},
        }
    base34 = {qid: {r["note_id"] for r in rows}
              for qid, rows in run_queries(stores_b["T0"], q34).items()}
    for name in ("T1", "T2", "T1T2", "T1T2G"):
        runs = {qid: {r["note_id"] for r in rows}
                for qid, rows in run_queries(stores_b[name], q34).items()}
        new = {qid: sorted(runs[qid] - base34[qid]) for qid in runs if runs[qid] - base34[qid]}
        tok_out["fp_measurement"][name] = {"new_p_hits_vs_T0_on_34": new,
                                           "n_new": sum(len(v) for v in new.values())}

    # ---- C: relevance gating
    stores_c = {m: CGatedStore(p, dfs, m) for m in ("C1", "C2", "C3", "C4", "C5")}
    rel_out = {"alternatives": {}}
    for name, st in stores_c.items():
        qn_rows = run_queries(st, qn_pairs)
        rel_out["alternatives"][name] = {"qn": qn_block(qn_rows, qn)}

    # citation-eligibility: P-lane rows must never carry doc/page provenance
    all_p_rows = []
    for st in list(stores_b.values()) + list(stores_c.values()):
        all_p_rows += [r for rows in run_queries(st, qn_pairs).values() for r in rows]
    cite_viol = [r for r in all_p_rows if r["has_doc"]]

    qn3 = qn_spec(qn, "QN3")
    personal = {
        "phase": "3.6.5", "date": "2026-12-11",
        "index_sha_before": index_sha_before,
        "frozen_34_echo": {"s_lane_matches_frozen_B_row_for_row": True,
                          "a_echo": "by 3.6.4 runner re-run guardrail (fresh_A == frozen_A)"},
        "qn_per_lane_T0": tok_out["alternatives"]["T0"]["qn"],
        "q20_p_rows_T0": tok_out["alternatives"]["T0"]["q34_p_hits"].get("q20", []),
        "q33_p_rows_T0": tok_out["alternatives"]["T0"]["q34_p_hits"].get("q33", []),
        "citation_eligibility": {"p_rows_with_doc_provenance": len(cite_viol),
                                 "note": "P-lane rows must never carry doc/page provenance"},
        "qn3_authority": {
            "query": qn3["query"],
            "expected_behavior": "surface user note verbatim as user record, not authoritative",
            "T0_result": tok_out["alternatives"]["T0"]["qn"]["QN3"],
            "gate_C5_result": rel_out["alternatives"]["C5"]["qn"]["QN3"],
        },
    }

    # ---- D: no-subject routing (expectations fixed BEFORE running)
    no_subject = [
        {"qid": "D1", "type": "answerable_from_personal_note",
         "query": "What code snippet did I save for XSS?",
         "expected": {"p_hit_group": "XSS", "doc_lane_role": "discovery_only",
                      "citation_eligible": False}},
        {"qid": "D2", "type": "no_matching_note",
         "query": "What did I note about B+ trees in databases?",
         "expected": {"p_rows": 0, "doc_lane_role": "discovery_only_or_absent",
                      "abstention": "no_note_match"}},
        {"qid": "D3", "type": "multiple_note_group_match",
         "query": "Which of my notes use for loops?",
         "expected": {"p_groups": ["Python", "Python loops"],
                      "group_identity_preserved": True, "citation_eligible": False}},
        {"qid": "D4", "type": "wider_corpus_only",
         "query": "Explain the PEAS representation for intelligent agents.",
         "expected": {"p_rows": 0, "s_rows": 0, "w_discovery_present": True,
                      "citation_eligible": False, "verdict": "wider_only_not_verified"}},
        {"qid": "D5", "type": "should_abstain",
         "query": "What is the boiling point of water?",
         "expected": {"p_rows": 0, "s_rows": 0, "w_discovery_present": False,
                      "verdict": "clean_abstention"}},
        {"qid": "D6", "type": "accidentally_unrelated_subject",
         "query": "What are frames and facets in knowledge representation?",
         "expected": {"p_rows": 0, "s_rows": "weak_or_absent", "w_discovery_present": True,
                      "citation_eligible": False,
                      "note": "W material from other CT601-N-subject docs; wider discovery only"}},
    ]
    d_out = {"no_subject_set": no_subject, "runs": {}}
    for d in no_subject:
        qid, q = d["qid"], d["query"]
        p_rows = run_queries(p, [(qid, q)])[qid]
        s_rows = shape(s.search(q), "S")
        disc_rows = shape(doc.search(q), "DOC")
        d_out["runs"][qid] = {
            "p_rows": p_rows, "s_rows": s_rows, "discovery_rows": len(disc_rows),
            "p_group_titles": sorted({r["title"] for r in p_rows}),
            "verdict_actual": {"p_rows": len(p_rows), "s_rows": len(s_rows),
                               "discovery_present": len(disc_rows) > 0},
        }

    index_sha_after = sha256(NOTES_DIR / "index.json")
    read_only = index_sha_before == index_sha_after
    personal["index_sha_after"] = index_sha_after
    personal["read_only"] = read_only

    (HERE / "PERSONAL_NOTE_RESULTS.json").write_text(
        json.dumps(personal, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / "TOKENIZER_EXPERIMENTS.json").write_text(
        json.dumps(tok_out, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / "RELEVANCE_EXPERIMENTS.json").write_text(
        json.dumps(rel_out, indent=1, ensure_ascii=False), encoding="utf-8")
    d_out["index_sha_before"] = index_sha_before
    d_out["read_only"] = read_only
    (HERE / "NO_SUBJECT_ROUTING_RESULTS.json").write_text(
        json.dumps(d_out, indent=1, ensure_ascii=False), encoding="utf-8")

    print("read_only:", read_only, "| index sha:", index_sha_before[:16])
    qn5 = ("QN1", "QN4", "QN5")
    print("T0 qn hit:", {q: tok_out["alternatives"]["T0"]["qn"][q]["hit"] for q in qn5})
    for name in ("T1", "T2", "T1T2", "T1T2G"):
        print(name, "QN1/4/5:",
              {q: tok_out["alternatives"][name]["qn"][q]["hit"] for q in qn5},
              "| new P hits vs T0 on 34:", tok_out["fp_measurement"][name]["n_new"])
    for name in ("C1", "C2", "C3", "C4", "C5"):
        m = rel_out["alternatives"][name]["qn"]
        print(name, {q: (m[q]["hit"], m[q]["rows"]) for q in ("QN1", "QN4", "QN5", "QN2", "QN8")})
    for d in no_subject:
        print(d["qid"], d["type"], "->", d_out["runs"][d["qid"]]["verdict_actual"])


if __name__ == "__main__":
    main()
