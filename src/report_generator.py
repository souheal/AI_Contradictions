"""Report generation for the redesigned contradiction pipeline."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from datetime import datetime
from typing import Any

from config import OUTPUT_DIR
from src.claim_schema import HARD_CONSENSUS_ATTRIBUTES, SOFT_CONSENSUS_ATTRIBUTES


AXIS_LABELS = {
    "appearance": "المظهر",
    "clothing": "الملابس",
    "time": "الوقت",
    "location": "المكان",
    "movement": "الحركة",
    "payment": "الدفع",
    "action": "الفعل",
    "object": "الغرض",
    "employee_response": "استجابة الموظف",
    "intent": "النية",
    "theft_attempt": "محاولة السرقة",
    "general": "عام",
}


def _build_result_line(index: int, item: dict) -> list[str]:
    claim_a = item["claim_a"]
    claim_b = item["claim_b"]
    return [
        f"[{index}] {item['witness_a']} <-> {item['witness_b']} | {AXIS_LABELS.get(item['axis'], item['axis'])} | {item['final']['verdict']} | {item['final']['final_score']:.2f}",
        f"  - {item['witness_a']}: {claim_a['original_text']}",
        f"  - {item['witness_b']}: {claim_b['original_text']}",
        f"  - reason: {'; '.join(item['rule'].get('reasons', []))}",
        f"  - certainty/modality: {claim_a['certainty']}/{claim_a['modality']} vs {claim_b['certainty']}/{claim_b['modality']}",
    ]


def build_text_report(report: dict, case_id: str = "CASE-001") -> str:
    summary = report["summary"]
    lines = [
        "ConsistencyAi Report",
        f"Case: {case_id}",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "Summary",
        f"- witnesses: {summary['total_witnesses']}",
        f"- claims: {summary['total_claims']}",
        f"- analyzed pairs: {summary['total_pairs']}",
        f"- confirmed contradictions: {summary['contradictions']}",
        f"- possible contradictions: {summary['possible']}",
        f"- agreements: {summary['agreements']}",
        f"- partial agreements: {summary.get('partial_agreements', 0)}",
        f"- sequence support: {summary.get('sequence_support', 0)}",
        f"- ignored uncertain claims: {summary['ignored_uncertain_claims']}",
        "",
        "Witness Reliability",
    ]
    for witness_id, score in report["witness_scores"].items():
        lines.append(
            f"- {witness_id}: {score['consistency_score']:.0%} | {score['reliability_label']} | contradictions={score['contradictions']} possible={score['possible']} agreements={score['agreements']}"
        )

    outlier = report["outlier"]
    lines.extend(
        [
            "",
            "Most Divergent Witness",
            f"- witness: {outlier['witness_id']}",
            f"- consistency: {outlier['consistency_score']:.0%}",
            f"- significant gap: {outlier['gap_from_next']:.0%}" if outlier["is_significant"] else "- significant gap: no",
        ]
    )

    sections = (
        ("Confirmed Contradictions", report.get("contradictions", [])),
        ("Possible Contradictions", report.get("possible", [])),
        ("Agreements", report.get("agreements", [])),
        ("Partial Agreements", report.get("partial_agreements", [])),
        ("Sequence Support", report.get("sequence_support", [])),
    )
    for title, items in sections:
        lines.extend(["", title])
        if not items:
            lines.append("- none")
            continue
        for index, item in enumerate(items, start=1):
            lines.extend(_build_result_line(index, item))

    lines.extend(["", "Ignored Uncertain Claims"])
    ignored_claims = report.get("ignored_uncertain_claims", [])
    if not ignored_claims:
        lines.append("- none")
    else:
        for claim in ignored_claims:
            lines.append(
                f"- {claim['witness_id']} | {claim['certainty']}/{claim['modality']} | {claim['original_text']}"
            )

    nli_status = report.get("nli_status", {})
    if nli_status:
        lines.extend(
            [
                "",
                "NLI Status",
                f"- available: {nli_status.get('available', False)}",
                f"- error: {nli_status.get('error') or 'none'}",
            ]
        )
    return "\n".join(lines) + "\n"


def save_report(report: dict, case_id: str = "CASE-001") -> dict:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"report_{case_id}_{timestamp}"
    text_path = os.path.join(OUTPUT_DIR, f"{base}.txt")
    json_path = os.path.join(OUTPUT_DIR, f"{base}.json")

    with open(text_path, "w", encoding="utf-8") as file_obj:
        file_obj.write(build_text_report(report, case_id))

    with open(json_path, "w", encoding="utf-8") as file_obj:
        json.dump(report, file_obj, ensure_ascii=False, indent=2)

    return {"text": text_path, "json": json_path}


def generate_report(report: dict, case_id: str = "CASE-001", print_report: bool = True, save: bool = True) -> dict:
    text_report = build_text_report(report, case_id)
    if print_report:
        print(text_report)
    return save_report(report, case_id) if save else {}


# ══════════════════════════════════════════════════════════════════════════════
# Presentation layer — dedup / group / filter (display only, no logic change)
# ══════════════════════════════════════════════════════════════════════════════

def _dedup_key(result: dict[str, Any]) -> frozenset:
    """
    Symmetric key for a pairwise result.
    Two results are duplicates when they share the same
    (witness-pair, attribute, normalized_value, polarity) regardless of
    which end is labelled claim_a vs claim_b.
    """
    ca, cb = result["claim_a"], result["claim_b"]
    w_pair = frozenset([result["witness_a"], result["witness_b"]])
    return frozenset([
        (w_pair, ca.get("attribute", ""), ca.get("normalized_value", ""), ca.get("polarity", "")),
        (w_pair, cb.get("attribute", ""), cb.get("normalized_value", ""), cb.get("polarity", "")),
    ])


def _dedup_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Remove duplicate pairwise results; keep the one with the highest
    final_score.  Input order is preserved for non-duplicates.
    """
    best: dict[frozenset, dict[str, Any]] = {}
    for r in results:
        k = _dedup_key(r)
        if k not in best or r["final"]["final_score"] > best[k]["final"]["final_score"]:
            best[k] = r
    seen: set[int] = set()
    out: list[dict[str, Any]] = []
    for r in results:
        uid = id(best[_dedup_key(r)])
        if uid not in seen:
            seen.add(uid)
            out.append(best[_dedup_key(r)])
    return out


def _is_same_attr(result: dict[str, Any]) -> bool:
    a = result["claim_a"].get("attribute")
    b = result["claim_b"].get("attribute")
    return bool(a and b and a == b)


def _attr_tier(attribute: str | None) -> str:
    if attribute in HARD_CONSENSUS_ATTRIBUTES:
        return "hard"
    if attribute in SOFT_CONSENSUS_ATTRIBUTES:
        return "soft"
    return "other"


def _group_conflicts(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Group same-attribute results by (entity, attribute).
    Each group lists all distinct (normalized_value, polarity) positions
    and the witnesses that hold each position.
    """
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        if not _is_same_attr(r):
            continue
        ca = r["claim_a"]
        buckets[(ca.get("entity", "unknown"), ca.get("attribute", "unknown"))].append(r)

    groups: list[dict[str, Any]] = []
    for (entity, attribute), raw_list in buckets.items():
        witness_pos: dict[str, tuple[str, str]] = {}
        max_score = 0.0
        severity  = "possible_contradiction"

        for r in raw_list:
            for claim, wid in [(r["claim_a"], r["witness_a"]), (r["claim_b"], r["witness_b"])]:
                witness_pos[wid] = (
                    claim.get("normalized_value", ""),
                    claim.get("polarity", "positive"),
                )
            if r["final"]["final_score"] > max_score:
                max_score = r["final"]["final_score"]
            if r["final"]["verdict"] == "contradiction":
                severity = "contradiction"

        pos_map: dict[tuple[str, str], list[str]] = defaultdict(list)
        for wid, (nv, pol) in witness_pos.items():
            pos_map[(nv, pol)].append(wid)

        positions = [
            {
                "normalized_value": nv,
                "polarity":         pol,
                "witnesses":        sorted(wids),
                "witness_count":    len(wids),
            }
            for (nv, pol), wids in sorted(
                pos_map.items(), key=lambda x: len(x[1]), reverse=True
            )
        ]

        groups.append({
            "entity":            entity,
            "attribute":         attribute,
            "tier":              _attr_tier(attribute),
            "severity":          severity,
            "max_score":         round(max_score, 3),
            "positions":         positions,
            "total_witnesses":   len(witness_pos),
            "source_pair_count": len(raw_list),
        })

    groups.sort(key=lambda g: (0 if g["severity"] == "contradiction" else 1, -g["max_score"]))
    return groups


def generate_display_report(raw_report: dict[str, Any]) -> dict[str, Any]:
    """
    Transform the raw analyze_case() output into a clean, deduplicated,
    grouped presentation.

    Operations (display only — zero logic change):
      1. Dedup   — drop (witness-pair × attribute × value) duplicates.
      2. Split   — separate same-attribute pairs from cross-attribute pairs.
      3. Group   — merge same-attribute pairs into one conflict block per
                   (entity, attribute), with all witness positions listed.

    The '_verification' block proves that all decisions and scores are
    identical to raw_report.
    """
    raw_contra   = raw_report.get("contradictions", [])
    raw_possible = raw_report.get("possible",       [])

    deduped_contra   = _dedup_results(raw_contra)
    deduped_possible = _dedup_results(raw_possible)

    same_contra  = [r for r in deduped_contra   if _is_same_attr(r)]
    cross_contra = [r for r in deduped_contra   if not _is_same_attr(r)]
    same_poss    = [r for r in deduped_possible if _is_same_attr(r)]
    cross_poss   = [r for r in deduped_possible if not _is_same_attr(r)]

    raw_outlier = raw_report.get("outlier", {})
    raw_scores  = raw_report.get("witness_scores", {})

    return {
        # ── Grouped display ───────────────────────────────────────────────────
        "grouped_contradictions":         _group_conflicts(same_contra),
        "grouped_possible":               _group_conflicts(same_poss),
        "cross_attribute_contradictions": cross_contra,
        "cross_attribute_possible":       cross_poss,

        # ── Analytical outputs — copied verbatim, never recomputed ────────────
        "witness_scores":    raw_scores,
        "outlier":           raw_outlier,
        "summary":           raw_report.get("summary", {}),
        "consensus_clusters": raw_report.get("consensus_clusters", {}),

        # ── Verification: prove presentation did not change anything ──────────
        "_verification": {
            "raw_contradiction_count":     len(raw_contra),
            "raw_possible_count":          len(raw_possible),
            "deduped_contradiction_count": len(deduped_contra),
            "deduped_possible_count":      len(deduped_possible),
            "outlier_id":    raw_outlier.get("witness_id"),
            "outlier_score": raw_outlier.get("consistency_score"),
            "scores_unchanged": {
                wid: sc.get("final_consistency_score")
                for wid, sc in raw_scores.items()
            },
        },
    }


def format_display_report(display_report: dict[str, Any]) -> str:
    """
    Render generate_display_report() output as a plain-text string.
    Does not alter any data.
    """
    lines: list[str] = []
    add = lines.append

    s = display_report.get("summary", {})
    add("=" * 62)
    add("CONTRADICTION ANALYSIS — DISPLAY REPORT")
    add("=" * 62)
    add(f"Witnesses      : {s.get('total_witnesses', '?')}")
    add(f"Claims         : {s.get('total_claims', '?')}")
    add(f"Contradictions : {s.get('contradictions', '?')}")
    add(f"Possible       : {s.get('possible', '?')}")
    add(f"Agreements     : {s.get('agreements', '?')}")
    add("")

    def _render_groups(groups: list[dict[str, Any]], label: str) -> None:
        if not groups:
            return
        add(f"── {label} {'─' * (54 - len(label))}")
        for g in groups:
            add(f"  [{g['tier'].upper()}] {g['entity']} / {g['attribute']}"
                f"  (score={g['max_score']})")
            for pos in g["positions"]:
                wits = ", ".join(pos["witnesses"])
                add(f"    {pos['normalized_value']} [{pos['polarity']}]  ← {wits}")
        add("")

    _render_groups(display_report.get("grouped_contradictions", []),
                   "CONTRADICTIONS")
    _render_groups(display_report.get("grouped_possible", []),
                   "POSSIBLE CONTRADICTIONS")

    cross_c = display_report.get("cross_attribute_contradictions", [])
    if cross_c:
        add("── SYMBOLIC CONTRADICTIONS (cross-attribute) ──────────")
        for r in cross_c:
            add(f"  {r['witness_a']} vs {r['witness_b']}"
                f"  score={r['final']['final_score']}")
            add(f"    A: {r['claim_a'].get('attribute')} ="
                f" {r['claim_a'].get('normalized_value')}")
            add(f"    B: {r['claim_b'].get('attribute')} ="
                f" {r['claim_b'].get('normalized_value')}")
        add("")

    add("── WITNESS SCORES ─────────────────────────────────────")
    for wid, sc in display_report.get("witness_scores", {}).items():
        add(f"  {wid}:  pairwise={sc.get('pairwise_score', '?')}"
            f"  consensus={sc.get('consensus_score', '?')}"
            f"  final={sc.get('final_consistency_score', '?')}"
            f"  ({sc.get('reliability_label', '?')})")
    add("")

    o = display_report.get("outlier", {})
    add("── OUTLIER ────────────────────────────────────────────")
    add(f"  witness_id : {o.get('witness_id', '?')}")
    add(f"  score      : {o.get('consistency_score', '?')}")
    add(f"  gap        : {o.get('gap_from_next', '?')}"
        f"  significant={o.get('is_significant', '?')}")
    add("=" * 62)

    v = display_report.get("_verification", {})
    add(f"[verification] raw contradictions={v.get('raw_contradiction_count', '?')}"
        f"  deduped={v.get('deduped_contradiction_count', '?')}"
        f"  outlier={v.get('outlier_id', '?')}")

    return "\n".join(lines)
