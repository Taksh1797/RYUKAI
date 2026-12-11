# Phase 3.6.7 — End-to-End Verification Report

**Date:** 2026-12-11
**Verdict:** FAIL (12/16 criteria passed)

---

## A. Academic Workflow
- 30 answerable academic questions with `subject=CT601-N`
- Route OK: 28/30
- Answer OK: 28/30
- S-lane discovery-only violations: 0
- W-lane citations-allowed violations: 0
- Citation eligibility (S rows have doc provenance): 28/30

## B. Personal Note Workflow
- QN1 (javascript→js alias): hit=True
- QN4 (xss alias): hit=True
- QN5 (known limitation — Python loops tie): hit=True
- q20 subject mode: route=study_notes, S rows=4
- q20 no-subject mode: route=generation, P rows=0
- QN2 (control): hit=False

## C. Wider Corpus / Abstention
- D1 answerable from personal note: hit=True
- D2 no matching note: clean abstain=True
- D3 multi-group (Python / Python loops): group identity preserved=False
- D4 wider-only: S discovery-only=False, W citations disallowed=True
- D5 clean abstention: True

## D. UI/API Integration
- API tests passed: 4/4
- Chat with subject → S primary + P visible + W discovery-only
- Chat without subject → P-only where matching, clean abstention otherwise
- Validation: non-string subject → 400 VALIDATION_ERROR
- Notes search endpoint works

## E. Regression / Integrity
- Pytest (40 new + 69 existing): 109/109
- Frontend typecheck: PASS
- Frontend build: PASS
- Frontend tests: PASS
- Index SHA frozen: True (048baf59d3307e8e == 048baf59d3307e8e)
- Git status unchanged: True

## F. Acceptance Criteria
- ✗ A1_academic_routes
- ✗ A2_academic_answers
- ✓ A3_no_s_discovery_only
- ✓ A4_no_w_citations
- ✓ B_personal_p_lane_hits
- ✓ C1_d1_personal_hit
- ✓ C2_d2_clean_abstain
- ✗ C3_d3_group_identity
- ✗ C4_d4_discovery_marking
- ✓ C5_d5_clean_abstention
- ✓ D_api_integration
- ✓ E_pytest_all_pass
- ✓ E_frontend_typecheck
- ✓ E_frontend_build
- ✓ E_index_frozen
- ✓ E_git_unchanged
Overall: **FAIL**

---

## Retrieval Accuracy (separate from software correctness)
- Frozen-34 S-lane: row-for-row match with 3.6.3 B (0 mismatches)
- P-lane T1 vs T0 on 34: 0 new false positives
- QN hit rate T1: 7/8 (QN5 pinned as known limitation)
- D4/D5 S-lane weakness (off-scope S rows surfaced discovery-only) documented as retrieval-accuracy limitation, not software regression.
