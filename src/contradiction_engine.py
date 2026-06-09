"""Hybrid contradiction analysis for Arabic multi-witness testimonies."""

from __future__ import annotations

import re
import json
from collections import defaultdict
from typing import Any

from config import (
    OUTPUT_DIR,
    FINAL_AGREEMENT_THRESHOLD,
    FINAL_CONTRADICTION_THRESHOLD,
    FINAL_POSSIBLE_THRESHOLD,
    MIN_SIGNAL_THRESHOLD,
    get_reliability_label,
    get_severity,
)
from src.claim_aligner import align_all_witnesses
from src.claim_schema import (
    compare_attributes,
    EXCLUSIVE_VALUE_PAIRS_HARD,
    HARD_CONSENSUS_ATTRIBUTES,
    SOFT_CONSENSUS_ATTRIBUTES,
    CONSENSUS_TIER_WEIGHTS,
    OBJECT_PRESENCE_ATTRIBUTE_ALIASES,
    _entities_compatible,
)
from src.claim_extractor import process_testimony
from src.nli_detector import get_nli_status, predict_nli


COLOR_GROUPS = [
    {"اسود", "أسود", "سوداء", "داكن", "داكنة", "غامق", "غامقة"},
    {"ابيض", "أبيض", "بيضاء", "فاتح", "فاتحة"},
    {"ازرق", "أزرق", "زرقاء", "زرقي"},
    {"احمر", "أحمر", "حمراء", "حمر"},
    {"رمادي", "رمادية", "رصاصي"},
    {"اخضر", "أخضر", "خضراء", "خضر"},
    {"بني", "بنية", "بنيه"},
    {"اصفر", "أصفر", "صفراء"},
    {"بنفسجي", "بنفسجية"},
]
SYNONYM_GROUPS = [
    {"اسود", "أسود", "سوداء", "داكن", "داكنة", "غامق", "غامقة"},
    {"ابيض", "أبيض", "بيضاء", "فاتح", "فاتحة"},
    {"حقيبة", "شنطة", "كيس"},
    {"خرج", "غادر", "ذهب", "طلع"},
    {"ركب", "استقل"},
]
ANTONYM_GROUPS = [
    ({"طويل"}, {"قصير"}),
    ({"داخل"}, {"خارج"}),
    ({"شمال"}, {"جنوب"}),
    ({"paid"}, {"unpaid"}),
    ({"with_bag"}, {"without_bag"}),
]
HEIGHT_OPPOSITES = [({"طويل"}, {"قصير"})]
LOCATION_OPPOSITES = [
    ({"شمال", "الشمالي", "north"}, {"جنوب", "الجنوبي", "south"}),
    ({"امام", "أمام", "الامامي", "الأمامي", "front"}, {"خلف", "الخلفي", "back"}),
    ({"شرق", "الشرقي", "east"}, {"غرب", "الغربي", "west"}),
]
TIME_WORD_GROUPS = {
    "9": {"التاسعة", "٩", "9"},
    "10": {"العاشرة", "١٠", "10"},
    "morning": {"صباح", "صباحا"},
    "evening": {"مساء", "ليلا", "ليل"},
}
GENERIC_OBJECTS = {"شيء", "غرض", "شيء صغير", "غرض صغير"}
SEQUENCE_COMPATIBLE = {
    ("left_scene", "vehicle"),
    ("movement_target", "vehicle"),
}
_COMPARABLE_MOVEMENT_SUBTYPE_PAIRS: frozenset[frozenset] = frozenset({
    frozenset({"enter"}),
    frozenset({"exit"}),
    frozenset({"direction"}),
    frozenset({"run"}),
    frozenset({"walk"}),
    frozenset({"run", "walk"}),
    frozenset({"speed"}),
})

# Cross-relation-group pairs that are structurally comparable within the same event_tag.
# Based on RELATION_GROUPS semantics, not on specific scenarios.
# (e.g. concealment belongs to group "object" but is part of the "theft" event alongside
# theft_attempt from group "theft_attempt" — both describe the same event from different angles.)
_COMPATIBLE_CROSS_GROUP_PAIRS: frozenset[frozenset[str]] = frozenset({
    frozenset({"object", "theft_attempt"}),
})

# Movement subtypes that describe pace rather than direction or entry/exit.
# Polarity conflicts on these are softer than directional movement contradictions.
_MOVEMENT_PACE_SUBTYPES: frozenset[str] = frozenset({"run", "walk", "speed"})

IMPORTANT_EVENT_TAGS = {
    "collision": 1.45,
    "theft": 1.3,
    "payment": 1.2,
    "object": 1.15,
    "driver_behavior": 1.1,
}

# ── Semantic Validator Layer thresholds ───────────────────────────────────────
# Claim strength below this value is considered "low confidence" for SVL gating.
SV_LOW_CONFIDENCE_THRESHOLD: float = 0.35
# NLI score below this is treated as weak/ambiguous (does not confirm contradiction).
SV_NLI_STRONG_THRESHOLD: float = 0.65


def _normalize(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي")
    text = re.sub(r"\s+", " ", text)
    return text


def _tokens(text: str) -> set[str]:
    return set(_normalize(text).split())


def _structural_tokens(text: str) -> set[str]:
    return {token for token in re.split(r"[_\s]+", _normalize(text)) if token}


def _token_matches_group(tokens: set[str], group: set[str]) -> bool:
    for token in tokens:
        if any(token.startswith(item) or item.startswith(token) for item in group):
            return True
    return False


def _claim_strength(claim: dict[str, Any]) -> float:
    certainty = {"high": 1.0, "medium": 0.7, "low": 0.4}.get(claim.get("certainty", "medium"), 0.7)
    modality = {
        "observed": 1.0,
        "unknown": 0.8,
        "inferred": 0.6,
        "opinion": 0.35,
        "hearsay": 0.3,
    }.get(claim.get("modality", "unknown"), 0.75)
    return round(certainty * modality * claim.get("confidence", 0.6), 3)


def _score_from_claims(claim_a: dict[str, Any], claim_b: dict[str, Any], base_score: float, nli_only: bool = False) -> float:
    adjusted = base_score * ((0.60 * _claim_strength(claim_a)) + (0.60 * _claim_strength(claim_b)))
    if nli_only:
        adjusted *= 0.85
    return round(min(1.0, max(0.0, adjusted)), 3)


def _make_result(pair: dict[str, Any], verdict: str, score: float, reasons: list[str], evidence: str) -> dict[str, Any]:
    final = {
        "verdict": verdict,
        "final_score": score,
        "severity": get_severity(score) if verdict == "contradiction" else None,
        "evidence": evidence,
    }
    return {
        "witness_a": pair["witness_a"],
        "witness_b": pair["witness_b"],
        "axis": pair["axis"],
        "claim_a": pair["claim_a"],
        "claim_b": pair["claim_b"],
        "rule": {"reasons": reasons, "score": score},
        "final": final,
    }


def _make_debug_pair(pair: dict[str, Any], verdict: str, score: float, reasons: list[str], evidence: str, stage: str) -> dict[str, Any]:
    claim_a = pair["claim_a"]
    claim_b = pair["claim_b"]
    return {
        "witness_a": pair["witness_a"],
        "witness_b": pair["witness_b"],
        "axis": pair["axis"],
        "pair_weight": pair.get("pair_weight"),
        "similarity": pair.get("similarity"),
        "relation_match": pair.get("relation_match"),
        "relation_compatible": pair.get("relation_compatible"),
        "event_tag_match": pair.get("event_tag_match"),
        "event_tag_compatible": pair.get("event_tag_compatible"),
        "nli_allowed": pair.get("nli_allowed"),
        "comparability": pair.get("sv_comparability", pair.get("comparability")),
        "comparability_reason": pair.get("sv_comp_reason", pair.get("alignment_reason")),
        "claim_type_a": pair.get("sv_claim_type_a", pair.get("claim_type_a")),
        "claim_type_b": pair.get("sv_claim_type_b", pair.get("claim_type_b")),
        "negation_type_a": claim_a.get("negation_type"),
        "negation_type_b": claim_b.get("negation_type"),
        "entity": claim_a.get("entity") if claim_a.get("entity") == claim_b.get("entity") else [claim_a.get("entity"), claim_b.get("entity")],
        "attribute": claim_a.get("attribute") if claim_a.get("attribute") == claim_b.get("attribute") else [claim_a.get("attribute"), claim_b.get("attribute")],
        "normalized_value": claim_a.get("normalized_value") if claim_a.get("normalized_value") == claim_b.get("normalized_value") else [claim_a.get("normalized_value"), claim_b.get("normalized_value")],
        "claim_a": claim_a,
        "claim_b": claim_b,
        "verdict": verdict,
        "final_score": score,
        "reasons": reasons,
        "evidence": evidence,
        "stage": stage,
    }


def _same_or_generic_object(value_a: str, value_b: str) -> bool:
    norm_a = _normalize(value_a)
    norm_b = _normalize(value_b)
    if norm_a == norm_b:
        return True
    if norm_a in norm_b or norm_b in norm_a:
        return True
    if norm_a in GENERIC_OBJECTS or norm_b in GENERIC_OBJECTS:
        return True
    return False


def _synonym_overlap(value_a: str, value_b: str) -> bool:
    tokens_a = _tokens(value_a)
    tokens_b = _tokens(value_b)
    for group in SYNONYM_GROUPS:
        if _token_matches_group(tokens_a, group) and _token_matches_group(tokens_b, group):
            return True
    return False


def _antonym_overlap(value_a: str, value_b: str) -> bool:
    tokens_a = _tokens(value_a) | {_normalize(value_a)}
    tokens_b = _tokens(value_b) | {_normalize(value_b)}
    for left_group, right_group in ANTONYM_GROUPS:
        if (_token_matches_group(tokens_a, left_group) and _token_matches_group(tokens_b, right_group)) or (_token_matches_group(tokens_a, right_group) and _token_matches_group(tokens_b, left_group)):
            return True
    return False


def _attributes_close(attr_a: str | None, attr_b: str | None) -> bool:
    if not attr_a or not attr_b:
        return False
    norm_a = _normalize(attr_a)
    norm_b = _normalize(attr_b)
    if norm_a == norm_b:
        return True

    tokens_a = _structural_tokens(attr_a)
    tokens_b = _structural_tokens(attr_b)
    return bool(tokens_a & tokens_b)


def _same_dimension_family(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
    group_a = ca.get("relation_group")
    group_b = cb.get("relation_group")
    entity_a = ca.get("entity")
    entity_b = cb.get("entity")
    if not group_a or not group_b or group_a != group_b:
        return False
    if entity_a and entity_b and _entities_compatible(entity_a, entity_b):
        return True
    relation_a = ca.get("relation")
    relation_b = cb.get("relation")
    return bool(relation_a and relation_b and relation_a == relation_b)


def _normalized_value_overlap(value_a: Any, value_b: Any) -> bool:
    if not value_a or not value_b:
        return False

    norm_a = _normalize(str(value_a))
    norm_b = _normalize(str(value_b))
    if norm_a == norm_b:
        return True
    if _antonym_overlap(norm_a, norm_b):
        return False

    tokens_a = _structural_tokens(str(value_a))
    tokens_b = _structural_tokens(str(value_b))
    if tokens_a and tokens_b and (tokens_a & tokens_b):
        return True
    if _synonym_overlap(norm_a, norm_b):
        return True
    if norm_a in norm_b or norm_b in norm_a:
        return True
    return False


def _structural_bridge_compatible(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
    same_family = _same_dimension_family(ca, cb)
    if same_family:
        return True

    entity_a = ca.get("entity")
    entity_b = cb.get("entity")
    if not entity_a or not entity_b or not _entities_compatible(entity_a, entity_b):
        return False

    attr_close = _attributes_close(ca.get("attribute"), cb.get("attribute"))
    value_overlap = _normalized_value_overlap(ca.get("normalized_value"), cb.get("normalized_value"))
    return attr_close or value_overlap


def _is_uncertainty_claim(claim: dict[str, Any]) -> bool:
    if claim.get("negation_type") == "observation_negation":
        return True
    if claim.get("certainty") == "low":
        return True
    if claim.get("modality") in {"opinion", "hearsay", "inferred"}:
        return True
    return False


def _comparison_anchor_present(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
    return (
        _attributes_close(ca.get("attribute"), cb.get("attribute"))
        or _normalized_value_overlap(ca.get("normalized_value"), cb.get("normalized_value"))
    )


def _entity_anchor_present(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
    entity_a = ca.get("entity")
    entity_b = cb.get("entity")
    return bool(entity_a and entity_b and _entities_compatible(entity_a, entity_b))


def _normalized_values_present(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
    return bool(ca.get("normalized_value") and cb.get("normalized_value"))


def _same_semantic_attribute_for_final_verdict(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
    attr_a = ca.get("attribute")
    attr_b = cb.get("attribute")
    if attr_a and attr_b and attr_a == attr_b:
        return True

    return bool(
        ca.get("entity") == cb.get("entity") == "event"
        and ca.get("event_tag")
        and ca.get("event_tag") == cb.get("event_tag")
        and ca.get("axis")
        and ca.get("axis") == cb.get("axis")
        and _dimensionally_comparable(ca, cb)
    )


def _comparable_values_for_final_verdict(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
    if _normalized_values_present(ca, cb):
        if ca.get("attribute") == cb.get("attribute"):
            return True
        return _normalized_value_overlap(ca.get("normalized_value"), cb.get("normalized_value"))

    return bool(
        ca.get("attribute")
        and ca.get("attribute") == cb.get("attribute")
        and ca.get("polarity") != cb.get("polarity")
        and "factual_negation" in {ca.get("negation_type"), cb.get("negation_type")}
    )


def _same_entity_same_aspect(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
    entity_a = ca.get("entity")
    entity_b = cb.get("entity")
    if not entity_a or not entity_b or not _entities_compatible(entity_a, entity_b):
        return False

    relation_group_a = ca.get("relation_group")
    relation_group_b = cb.get("relation_group")
    if not relation_group_a or relation_group_a != relation_group_b:
        return False

    subtype_a = ca.get("movement_subtype")
    subtype_b = cb.get("movement_subtype")
    if subtype_a is not None and subtype_b is not None:
        return frozenset({subtype_a, subtype_b}) in _COMPARABLE_MOVEMENT_SUBTYPE_PAIRS
    return True


def _dimensionally_comparable(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
    return (
        _attributes_close(ca.get("attribute"), cb.get("attribute"))
        or _normalized_value_overlap(ca.get("normalized_value"), cb.get("normalized_value"))
        or _same_entity_same_aspect(ca, cb)
    )


def _claim_dimension(claim: dict[str, Any]) -> str:
    if _is_temporal_dimension(claim):
        return "temporal"
    return "general"


def _contradiction_allowed(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
    return bool(
        ca.get("event_tag")
        and ca.get("event_tag") == cb.get("event_tag")
        and ca.get("attribute")
        and ca.get("attribute") == cb.get("attribute")
        and _entities_compatible(ca.get("entity", ""), cb.get("entity", ""))
        and ca.get("polarity") != cb.get("polarity")
    )


def _is_temporal_dimension(claim: dict[str, Any]) -> bool:
    return (
        claim.get("attribute") == "temporal"
        or claim.get("relation_group") == "time"
        or claim.get("axis") == "time"
        or claim.get("relation") == "time"
    )


def _apply_observation_negation_override(
    claim_a: dict[str, Any],
    claim_b: dict[str, Any],
    verdict: str,
    score: float,
    reasons: list[str],
    evidence: str,
) -> tuple[str, float, list[str], str]:
    if claim_a.get("negation_type") != "observation_negation" and claim_b.get("negation_type") != "observation_negation":
        return verdict, score, reasons, evidence
    if verdict != "contradiction":
        return verdict, score, reasons, evidence
    if not _comparison_anchor_present(claim_a, claim_b):
        return "neutral", 0.0, reasons + ["Observation negation is not factual contradiction without strong alignment."], evidence
    return "possible_contradiction", min(score, FINAL_CONTRADICTION_THRESHOLD - 0.001), reasons + ["Observation negation is not factual negation, so direct contradiction is downgraded."], evidence


def _is_sequence_compatible(claim_a: dict[str, Any], claim_b: dict[str, Any]) -> bool:
    relation_pair = (claim_a.get("relation"), claim_b.get("relation"))
    reverse_relation_pair = (claim_b.get("relation"), claim_a.get("relation"))
    if relation_pair in {("movement_state", "vehicle"), ("movement_target", "vehicle"), ("object_presence", "vehicle"), ("object_presence", "movement_target")}:
        return True
    if reverse_relation_pair in {("movement_state", "vehicle"), ("movement_target", "vehicle"), ("object_presence", "vehicle"), ("object_presence", "movement_target")}:
        return True

    value_a = _normalize(claim_a.get("value", ""))
    value_b = _normalize(claim_b.get("value", ""))
    if (value_a, claim_b.get("relation")) in SEQUENCE_COMPATIBLE or (value_b, claim_a.get("relation")) in SEQUENCE_COMPATIBLE:
        return True
    if value_a == "left_scene" and "سيارة" in _normalize(claim_b.get("value", "")):
        return True
    if value_b == "left_scene" and "سيارة" in _normalize(claim_a.get("value", "")):
        return True
    if claim_a.get("event_tag") == claim_b.get("event_tag") == "movement":
        subtype_pair = {claim_a.get("movement_subtype"), claim_b.get("movement_subtype")}
        if subtype_pair == {"enter", "exit"} and claim_a.get("negation_type") == "none" and claim_b.get("negation_type") == "none":
            return True
        if subtype_pair <= {"exit", "leave", "run"} and claim_a.get("negation_type") == claim_b.get("negation_type") == "none":
            return True
    return False


def _nli_candidate(pair: dict[str, Any]) -> bool:
    claim_a = pair["claim_a"]
    claim_b = pair["claim_b"]
    if not pair.get("nli_allowed", False):
        return False
    if claim_a.get("axis") != claim_b.get("axis"):
        return False
    if claim_a.get("relation") != claim_b.get("relation"):
        return False
    value_a = claim_a.get("value", "")
    value_b = claim_b.get("value", "")
    if pair.get("similarity", 0) >= 0.75:
        return False
    if _synonym_overlap(value_a, value_b):
        return False
    if not _antonym_overlap(value_a, value_b):
        return False
    return True


def _detect_time_bucket(text: str) -> str | None:
    normalized = _normalize(text)
    for bucket, words in TIME_WORD_GROUPS.items():
        if any(word in normalized for word in words):
            return bucket
    numeric = re.search(r"\b(\d{1,2})\b", normalized)
    if numeric:
        return numeric.group(1)
    return None


def _refined_subtype(claim: dict[str, Any]) -> str | None:
    """
    Return the most specific structural dimension that identifies WHAT aspect of
    an event this claim describes.  Used only for incompatibility detection —
    never for scoring or verdict logic.

    Priority:
      1. movement_subtype  — explicit subtype set by the extractor (most specific)
      2. attribute         — from enrich_claim (general semantic key)
      3. relation_group    — semantic family fallback
    """
    subtype = claim.get("movement_subtype")
    if subtype:
        return subtype
    attr = claim.get("attribute")
    if attr:
        return attr
    return claim.get("relation_group")


def _dimensions_compatible(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
    """
    Return True when two claims can be meaningfully compared.

    Rules (all structural — no scenario-specific keywords):
      1. Missing relation_group on either side → pass through (legacy / unknown claims).
      2. Same relation_group + both have movement_subtype →
         check _COMPARABLE_MOVEMENT_SUBTYPE_PAIRS for the subtype pair.
      3. Same relation_group, subtype conflict can still pass when entity matches
         and attributes/normalized values clearly align.
      4. Different relation_groups → check _COMPATIBLE_CROSS_GROUP_PAIRS, then
         allow the same structural bridge as a recall-oriented fallback.
    """
    rg_a = ca.get("relation_group")
    rg_b = cb.get("relation_group")

    if not rg_a or not rg_b:
        return True  # cannot determine incompatibility without group info

    if rg_a == rg_b:
        sub_a = ca.get("movement_subtype")
        sub_b = cb.get("movement_subtype")
        if sub_a is not None and sub_b is not None:
            if frozenset({sub_a, sub_b}) in _COMPARABLE_MOVEMENT_SUBTYPE_PAIRS:
                return True
            return _structural_bridge_compatible(ca, cb)
        return True  # same group, no subtype conflict

    if frozenset({rg_a, rg_b}) in _COMPATIBLE_CROSS_GROUP_PAIRS:
        return True
    return _structural_bridge_compatible(ca, cb)


def _final_verdict_guard(claim_a: dict[str, Any], claim_b: dict[str, Any], verdict: str) -> tuple[bool, str | None]:
    if verdict not in {"agreement", "contradiction"}:
        return True, None

    if not _entity_anchor_present(claim_a, claim_b):
        return False, "Final verdict requires compatible entities."

    if not _same_semantic_attribute_for_final_verdict(claim_a, claim_b):
        return False, "Final verdict requires the same semantic attribute."

    if not _comparable_values_for_final_verdict(claim_a, claim_b):
        return False, "Final verdict requires comparable normalized values."

    if not _dimensionally_comparable(claim_a, claim_b):
        return False, "Final verdict requires claims to be structurally comparable."

    same_event_tag = claim_a.get("event_tag") and claim_a.get("event_tag") == claim_b.get("event_tag")
    if same_event_tag and not _dimensions_compatible(claim_a, claim_b):
        return False, "Final verdict blocked by cross-dimension mismatch within the same event."

    if _is_uncertainty_claim(claim_a) or _is_uncertainty_claim(claim_b):
        return False, "Final verdict cannot rely on weak-only or observationally limited claims."

    if verdict == "agreement":
        if claim_a.get("polarity") != claim_b.get("polarity"):
            return False, "Agreement requires compatible polarity."
        if not _normalized_value_overlap(claim_a.get("normalized_value"), claim_b.get("normalized_value")):
            return False, "Agreement requires compatible normalized values."

    return True, None


def _is_context_limited_claim(claim: dict[str, Any]) -> bool:
    if claim.get("subject") == "witness" and _is_temporal_dimension(claim):
        return True
    if claim.get("attribute") == "movement_pace":
        return True
    return False


def _has_strong_comparison_anchor(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
    return (
        _entity_anchor_present(ca, cb)
        and _same_semantic_attribute_for_final_verdict(ca, cb)
        and _dimensionally_comparable(ca, cb)
    )


def _hard_value_conflict(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
    attr_a = ca.get("attribute")
    attr_b = cb.get("attribute")
    if not attr_a or attr_a != attr_b:
        return False

    norm_a = _normalize(str(ca.get("normalized_value") or ""))
    norm_b = _normalize(str(cb.get("normalized_value") or ""))
    if norm_a and norm_b and norm_a == norm_b:
        return ca.get("polarity") != cb.get("polarity")

    for left, right in EXCLUSIVE_VALUE_PAIRS_HARD.get(attr_a, []):
        if frozenset({norm_a, norm_b}) == frozenset({_normalize(left), _normalize(right)}):
            return True
    return False


def _same_attribute_value_tension(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
    attr_a = ca.get("attribute")
    attr_b = cb.get("attribute")
    if not attr_a or attr_a != attr_b:
        return False
    norm_a = _normalize(str(ca.get("normalized_value") or ""))
    norm_b = _normalize(str(cb.get("normalized_value") or ""))
    if not norm_a or not norm_b or norm_a == norm_b:
        return False
    if _synonym_overlap(norm_a, norm_b):
        return False
    if _is_sequence_compatible(ca, cb):
        return False
    return True


def _is_soft_tension_attribute(attribute: str | None) -> bool:
    return bool(attribute and attribute in SOFT_CONSENSUS_ATTRIBUTES)


def _is_confident_contradiction(pair: dict[str, Any]) -> bool:
    ca = pair["claim_a"]
    cb = pair["claim_b"]
    if not _has_strong_comparison_anchor(ca, cb):
        return False
    if _is_uncertainty_claim(ca) or _is_uncertainty_claim(cb):
        return False
    if _is_context_limited_claim(ca) or _is_context_limited_claim(cb):
        return False
    if "observation_negation" in {ca.get("negation_type"), cb.get("negation_type")}:
        return False
    if _hard_value_conflict(ca, cb):
        return True
    return _same_attribute_value_tension(ca, cb) and not _is_soft_tension_attribute(ca.get("attribute"))


def _is_confident_agreement(pair: dict[str, Any]) -> bool:
    ca = pair["claim_a"]
    cb = pair["claim_b"]
    if not _has_strong_comparison_anchor(ca, cb):
        return False
    if _is_uncertainty_claim(ca) or _is_uncertainty_claim(cb):
        return False
    if _is_context_limited_claim(ca) or _is_context_limited_claim(cb):
        return False
    if ca.get("polarity") != cb.get("polarity"):
        return False
    return (
        _normalized_value_overlap(ca.get("normalized_value"), cb.get("normalized_value"))
        or _is_sequence_compatible(ca, cb)
    )


def _is_meaningful_possible(pair: dict[str, Any]) -> bool:
    ca = pair["claim_a"]
    cb = pair["claim_b"]
    if _is_temporal_dimension(ca) != _is_temporal_dimension(cb):
        return False
    if _is_context_limited_claim(ca) and _is_context_limited_claim(cb) and not _comparison_anchor_present(ca, cb):
        return False
    if not (_comparison_anchor_present(ca, cb) or _has_strong_comparison_anchor(ca, cb)):
        return False
    if not _dimensionally_comparable(ca, cb):
        return False
    if _is_confident_contradiction(pair) or _is_confident_agreement(pair):
        return False

    uncertainty_present = _is_uncertainty_claim(ca) or _is_uncertainty_claim(cb)
    observation_limited = "observation_negation" in {ca.get("negation_type"), cb.get("negation_type")}
    polarity_conflict = ca.get("polarity") != cb.get("polarity")
    hard_conflict = _hard_value_conflict(ca, cb)

    if uncertainty_present and _comparison_anchor_present(ca, cb):
        return True
    if observation_limited and _comparison_anchor_present(ca, cb):
        return True
    if ca.get("attribute") == cb.get("attribute") == "movement_pace":
        return polarity_conflict or not _normalized_value_overlap(ca.get("normalized_value"), cb.get("normalized_value"))
    if _same_attribute_value_tension(ca, cb) and _is_soft_tension_attribute(ca.get("attribute")):
        return True
    if _has_strong_comparison_anchor(ca, cb) and (polarity_conflict or hard_conflict):
        return True
    return False


def _apply_evidence_confidence_gate(pair: dict[str, Any], verdict: str) -> tuple[str, str | None]:
    if verdict == "contradiction":
        if _is_confident_contradiction(pair):
            return verdict, None
        if _is_meaningful_possible(pair):
            return "possible_contradiction", "Evidence confidence gate downgraded contradiction to possible_contradiction."
        return "neutral", "Evidence confidence gate hid an unconfirmed contradiction."

    if verdict in {"agreement", "partial_agreement", "sequence_support"}:
        if _is_confident_agreement(pair):
            return verdict, None
        return "neutral", "Evidence confidence gate hid a low-confidence agreement."

    if verdict == "possible_contradiction":
        if _is_meaningful_possible(pair):
            return verdict, None
        return "neutral", "Evidence confidence gate hid a low-confidence possible contradiction."

    return verdict, None


def _symbolic_compare(pair: dict[str, Any]) -> tuple[str, float, list[str], str]:
    claim_a = pair["claim_a"]
    claim_b = pair["claim_b"]
    relation_a = claim_a.get("relation")
    relation_b = claim_b.get("relation")
    value_a = claim_a.get("value", "")
    value_b = claim_b.get("value", "")
    axis = pair["axis"]
    event_tag_a = claim_a.get("event_tag")
    event_tag_b = claim_b.get("event_tag")
    reasons: list[str] = []
    uncertainty_present = _is_uncertainty_claim(claim_a) or _is_uncertainty_claim(claim_b)
    if _claim_dimension(claim_a) != _claim_dimension(claim_b):
        return "neutral", 0.0, ["Claims belong to different semantic dimensions."], "symbolic"

    if _is_sequence_compatible(claim_a, claim_b):
        reasons.append("The two claims describe compatible sequential events, not opposing facts.")
        return "sequence_support", _score_from_claims(claim_a, claim_b, 0.72), reasons, "symbolic"

    if event_tag_a is not None and event_tag_a == event_tag_b and not _dimensionally_comparable(claim_a, claim_b):
        return "neutral", 0.0, [
            f"Same event tag ('{event_tag_a}') but claims are not dimensionally comparable."
        ], "symbolic"

    if event_tag_a is not None and event_tag_a == event_tag_b:
        if _is_temporal_dimension(claim_a) != _is_temporal_dimension(claim_b):
            return "neutral", 0.0, [
                f"Same event tag ('{event_tag_a}') but temporal and event/action dimensions are not comparable."
            ], "symbolic"

    # ── General attribute-based comparison (primary path — no hardcoded scenario rules) ──
    # attr_score already incorporates claim signal strength internally (via _claim_signal_strength),
    # so we use it directly instead of passing through _score_from_claims (which would double-penalize).
    # SOFT possible_contradiction is capped just below FINAL_CONTRADICTION_THRESHOLD so it is never
    # auto-upgraded to contradiction by _classify_pair — the schema already determined it's SOFT.
    attr_verdict, attr_score, attr_reasons, _ = compare_attributes(claim_a, claim_b)
    if attr_verdict not in {"neutral"}:
        if claim_a.get("attribute") == claim_b.get("attribute") == "movement_pace" and attr_verdict in {"possible_contradiction", "contradiction"}:
            return "neutral", 0.0, ["Movement pace differences alone are not treated as contradictions."], "attribute"
        if uncertainty_present and attr_verdict == "contradiction":
            attr_reasons = list(attr_reasons) + ["At least one claim is uncertain, so direct contradiction is downgraded."]
            attr_verdict = "possible_contradiction"
        final_score = attr_score
        if attr_verdict == "possible_contradiction":
            final_score = min(final_score, FINAL_CONTRADICTION_THRESHOLD - 0.001)
        return _apply_observation_negation_override(
            claim_a,
            claim_b,
            attr_verdict,
            round(min(1.0, max(0.0, final_score)), 3),
            attr_reasons,
            "attribute",
        )

    if event_tag_a is not None and event_tag_a == event_tag_b and not _comparison_anchor_present(claim_a, claim_b):
        return "neutral", 0.0, [
            f"Same event tag ('{event_tag_a}') without attribute/value alignment — claims are not comparable."
        ], "symbolic"

    # ── General dimension-compatibility guard ─────────────────────────────────
    # Within the same broad event_tag, claims that describe structurally different
    # dimensions of the event (different relation_group or incompatible movement
    # subtypes) are not directly comparable and must not produce false conflicts.
    # Dimension is derived from claim structure only — no scenario keywords.
    if event_tag_a is not None and event_tag_a == event_tag_b:
        if not _dimensions_compatible(claim_a, claim_b):
            return "neutral", 0.0, [
                f"Same event tag ('{event_tag_a}') but structurally incompatible dimensions "
                f"('{_refined_subtype(claim_a)}' vs '{_refined_subtype(claim_b)}') — "
                f"claims describe different aspects of the event."
            ], "symbolic"

    if event_tag_a == event_tag_b == "movement":
        subtype_a = claim_a.get("movement_subtype")
        subtype_b = claim_b.get("movement_subtype")
        neg_type_a = claim_a.get("negation_type", "none")
        neg_type_b = claim_b.get("negation_type", "none")
        pair_values = {_normalize(value_a), _normalize(value_b)}

        if {subtype_a, subtype_b} == {"direction"}:
            if pair_values == {"toward_alley", "toward_main_street"}:
                reasons.append("Different movement directions were reported for the same movement event.")
                return "possible_contradiction", _score_from_claims(claim_a, claim_b, 0.86), reasons, "symbolic"

        if {subtype_a, subtype_b} <= {"run", "walk"} or ({subtype_a, subtype_b} & {"run"} and {subtype_a, subtype_b} & {"walk"}):
            return "neutral", 0.0, ["Movement pace differences alone are not treated as contradictions."], "symbolic"

        # Pace subtype with opposite polarity (e.g. "ran" vs "did not run") is at
        # most a possible contradiction — not a hard one.  Catches the case where
        # one claim has a pace subtype and the other has no subtype or a different
        # one, which falls through the subset check above.
        if claim_a.get("polarity") != claim_b.get("polarity"):
            if subtype_a in _MOVEMENT_PACE_SUBTYPES or subtype_b in _MOVEMENT_PACE_SUBTYPES:
                reasons.append("Pace-related movement conflict is not treated as direct contradiction.")
                return "possible_contradiction", _score_from_claims(claim_a, claim_b, 0.55), reasons, "symbolic"

        if relation_a == relation_b and subtype_a == subtype_b and claim_a.get("polarity") != claim_b.get("polarity"):
            if "observation_negation" in {neg_type_a, neg_type_b}:
                reasons.append("One witness did not observe the same movement event, which is weaker than direct negation.")
                return "possible_contradiction", _score_from_claims(claim_a, claim_b, 0.62), reasons, "symbolic"
            if uncertainty_present:
                reasons.append("Same movement subtype with opposite polarity, but one claim is uncertain.")
                return "possible_contradiction", _score_from_claims(claim_a, claim_b, 0.62), reasons, "symbolic"
            reasons.append("Direct polarity conflict on the same movement subtype.")
            return "contradiction", _score_from_claims(claim_a, claim_b, 0.9), reasons, "symbolic"

        if subtype_a == subtype_b == "enter" and "entered_back_door" in pair_values and "observation_negation" in {neg_type_a, neg_type_b}:
            reasons.append("One witness reports entry through the back door while the other says they did not observe that entry.")
            return "possible_contradiction", _score_from_claims(claim_a, claim_b, 0.62), reasons, "symbolic"

        if "observation_negation" in {neg_type_a, neg_type_b} and {subtype_a, subtype_b} != {"enter"}:
            return "neutral", 0.0, ["Absence of observing entry does not contradict a different movement event."], "symbolic"

    if event_tag_a == event_tag_b == "driver_behavior":
        pair_values = {_normalize(value_a), _normalize(value_b)}
        if pair_values == {"did_not_stop", "slowed_down"}:
            reasons.append("Not stopping conflicts somewhat with slowing down, but both can describe a brief partial stop scenario.")
            return "possible_contradiction", _score_from_claims(claim_a, claim_b, 0.48), reasons, "symbolic"
        if pair_values == {"did_not_stop", "stopped"}:
            reasons.append("One witness says the driver did not stop while the other says he stopped briefly.")
            return "possible_contradiction", _score_from_claims(claim_a, claim_b, 0.5), reasons, "symbolic"
        if pair_values == {"did_not_exit_vehicle", "exited_vehicle"}:
            reasons.append("One witness says the driver stayed in the vehicle while the other says he got out.")
            return "possible_contradiction", _score_from_claims(claim_a, claim_b, 0.52), reasons, "symbolic"
        if pair_values == {"continued_driving", "stopped"}:
            reasons.append("Continuing to drive conflicts with stopping, but the duration may be unclear.")
            return "possible_contradiction", _score_from_claims(claim_a, claim_b, 0.48), reasons, "symbolic"
        if pair_values == {"continued_driving", "slowed_down"} or pair_values == {"left_quickly", "slowed_down"}:
            reasons.append("The driver behavior descriptions pull in different directions but may reflect a brief sequence.")
            return "possible_contradiction", _score_from_claims(claim_a, claim_b, 0.44), reasons, "symbolic"
        if pair_values == {"continued_driving", "did_not_exit_vehicle"} or pair_values == {"left_quickly", "did_not_exit_vehicle"}:
            reasons.append("Staying in the vehicle supports continued driving away from the scene.")
            return "partial_agreement", _score_from_claims(claim_a, claim_b, 0.76), reasons, "symbolic"
        if pair_values == {"did_not_stop", "left_quickly"} or pair_values == {"did_not_stop", "continued_driving"}:
            reasons.append("Both claims support the driver continuing rather than stopping.")
            return "partial_agreement", _score_from_claims(claim_a, claim_b, 0.8), reasons, "symbolic"
        if pair_values == {"stopped", "slowed_down"}:
            reasons.append("Both claims indicate some reduction in movement, though not at the same strength.")
            return "partial_agreement", _score_from_claims(claim_a, claim_b, 0.72), reasons, "symbolic"

    if event_tag_a == event_tag_b and event_tag_a not in {"driver_behavior", "object"} and claim_a.get("polarity") != claim_b.get("polarity"):
        if uncertainty_present:
            reasons.append("Same event tag with opposite polarity, but at least one claim is observationally uncertain.")
            return "possible_contradiction", _score_from_claims(claim_a, claim_b, 0.58), reasons, "symbolic"
        reasons.append("Same event tag with opposite polarity.")
        base_score = 0.98 if event_tag_a == "collision" else 0.93
        return "contradiction", _score_from_claims(claim_a, claim_b, base_score), reasons, "symbolic"

    if {event_tag_a, event_tag_b} == {"collision", "fall"} and claim_a.get("polarity") == claim_b.get("polarity") == "positive":
        reasons.append("One claim describes a collision while the other describes an independent fall for the same event.")
        return "contradiction", _score_from_claims(claim_a, claim_b, 0.9), reasons, "symbolic"

    if relation_a == relation_b and _normalize(value_a) == _normalize(value_b) and claim_a.get("polarity") == claim_b.get("polarity"):
        reasons.append("Matched subject, relation, polarity, and value.")
        return "agreement", _score_from_claims(claim_a, claim_b, 0.92), reasons, "symbolic"

    if relation_a == relation_b and relation_a not in {"object_action", "object_presence"} and claim_a.get("polarity") != claim_b.get("polarity") and _same_or_generic_object(value_a, value_b):
        if uncertainty_present:
            reasons.append("Aligned claim polarity differs, but one side is uncertain rather than directly contradictory.")
            return "possible_contradiction", _score_from_claims(claim_a, claim_b, 0.6), reasons, "symbolic"
        reasons.append("Direct polarity conflict on the same aligned claim.")
        return "contradiction", _score_from_claims(claim_a, claim_b, 0.96), reasons, "symbolic"

    if "concealment" in {relation_a, relation_b}:
        if {"not_hidden", "hidden_in_pocket"} <= {_normalize(value_a), _normalize(value_b)} or ("not_hidden" in {_normalize(value_a), _normalize(value_b)} and "جيب" in f"{value_a} {value_b}"):
            reasons.append("One witness denies concealment while the other describes hiding the item.")
            return "contradiction", _score_from_claims(claim_a, claim_b, 0.97), reasons, "symbolic"
        if _same_or_generic_object(value_a, value_b):
            reasons.append("Both witnesses describe the same concealment event.")
            return "partial_agreement", _score_from_claims(claim_a, claim_b, 0.88), reasons, "symbolic"

    if {relation_a, relation_b} <= {"payment_status", "payment_context"}:
        pair_values = {_normalize(value_a), _normalize(value_b)}
        if pair_values == {"paid", "unpaid"}:
            reasons.append("Direct payment vs non-payment conflict.")
            return "contradiction", _score_from_claims(claim_a, claim_b, 0.98), reasons, "symbolic"
        if pair_values == {"unpaid", "to_register"}:
            reasons.append("Claim of leaving unpaid conflicts with claim that the person was heading to the register.")
            return "contradiction", _score_from_claims(claim_a, claim_b, 0.81), reasons, "symbolic"
        if pair_values == {"paid", "to_register"}:
            reasons.append("Heading to the register supports a payment context.")
            return "partial_agreement", _score_from_claims(claim_a, claim_b, 0.74), reasons, "symbolic"

    if {relation_a, relation_b} <= {"movement_target", "movement_state", "payment_context"} and not (event_tag_a == event_tag_b == "movement"):
        pair_values = {_normalize(value_a), _normalize(value_b)}
        if pair_values == {"to_exit", "to_register"}:
            reasons.append("Different movement destination on the same aligned event: exit vs register.")
            return "contradiction", _score_from_claims(claim_a, claim_b, 0.86), reasons, "symbolic"
        if pair_values == {"left_scene", "to_register"}:
            reasons.append("Leaving the scene conflicts with heading to the register.")
            return "contradiction", _score_from_claims(claim_a, claim_b, 0.8), reasons, "symbolic"
        if pair_values == {"left_scene", "entered_scene"}:
            reasons.append("One claim says the person left the scene while the other says he entered it.")
            return "contradiction", _score_from_claims(claim_a, claim_b, 0.9), reasons, "symbolic"

    if relation_a == relation_b == "speed":
        fast_words = {"بسرعة", "سريعا", "سريعًا", "مسرعا", "مسرعًا"}
        calm_words = {"ببطء", "بهدوء"}
        tokens_a = _tokens(value_a)
        tokens_b = _tokens(value_b)
        if (_token_matches_group(tokens_a, fast_words) and _token_matches_group(tokens_b, calm_words)) or (_token_matches_group(tokens_a, calm_words) and _token_matches_group(tokens_b, fast_words)):
            return "neutral", 0.0, ["Speed differences alone are not treated as contradictions."], "symbolic"
        if tokens_a & tokens_b:
            reasons.append("Shared speed descriptor.")
            return "partial_agreement", _score_from_claims(claim_a, claim_b, 0.78), reasons, "symbolic"

    if {relation_a, relation_b} <= {"theft_attempt", "intent"}:
        pair_values = {_normalize(value_a), _normalize(value_b)}
        if {"theft_attempt", "no_theft_attempt"} <= pair_values or {"criminal_intent", "no_criminal_intent"} <= pair_values:
            reasons.append("Direct conflict about criminal intent or theft attempt.")
            return "contradiction", _score_from_claims(claim_a, claim_b, 0.95), reasons, "symbolic"

    if axis == "time":
        bucket_a = _detect_time_bucket(value_a or claim_a.get("time"))
        bucket_b = _detect_time_bucket(value_b or claim_b.get("time"))
        if bucket_a and bucket_b and bucket_a != bucket_b:
            reasons.append(f"Conflicting time anchors: {bucket_a} vs {bucket_b}.")
            return "contradiction", _score_from_claims(claim_a, claim_b, 0.88), reasons, "symbolic"
        if bucket_a and bucket_b and bucket_a == bucket_b:
            reasons.append("Same time anchor.")
            return "agreement", _score_from_claims(claim_a, claim_b, 0.82), reasons, "symbolic"

    if axis == "location":
        norm_a = claim_a.get("normalized_value")
        norm_b = claim_b.get("normalized_value")
        for left, right in [("north", "south"), ("east", "west"), ("front", "back")]:
            if (norm_a == left and norm_b == right) or (norm_a == right and norm_b == left):
                reasons.append("Opposite location descriptors were asserted for the same aligned fact.")
                return "contradiction", _score_from_claims(claim_a, claim_b, 0.9), reasons, "symbolic"
        tokens_a = _tokens(value_a or claim_a.get("location"))
        tokens_b = _tokens(value_b or claim_b.get("location"))
        for left_group, right_group in LOCATION_OPPOSITES:
            if (_token_matches_group(tokens_a, left_group) and _token_matches_group(tokens_b, right_group)) or (_token_matches_group(tokens_a, right_group) and _token_matches_group(tokens_b, left_group)):
                reasons.append("Opposite location descriptors were asserted for the same aligned fact.")
                return "contradiction", _score_from_claims(claim_a, claim_b, 0.9), reasons, "symbolic"
        if {"داخل", "خارج"} & tokens_a and {"داخل", "خارج"} & tokens_b:
            reasons.append("Inside/outside may reflect perspective or sequence without a shared time anchor.")
            return "neutral", 0.0, reasons, "symbolic"
        if tokens_a and tokens_b and (tokens_a & tokens_b or _synonym_overlap(value_a, value_b)):
            reasons.append("Shared or nearby location anchor.")
            return "partial_agreement", _score_from_claims(claim_a, claim_b, 0.72), reasons, "symbolic"
        return "neutral", 0.0, ["Location difference is not mutually exclusive."], "symbolic"

    if axis in {"appearance", "clothing"}:
        tokens_a = _tokens(value_a)
        tokens_b = _tokens(value_b)
        for left_group, right_group in HEIGHT_OPPOSITES:
            if (_token_matches_group(tokens_a, left_group) and _token_matches_group(tokens_b, right_group)) or (_token_matches_group(tokens_a, right_group) and _token_matches_group(tokens_b, left_group)):
                reasons.append("Opposite descriptive attributes: tall vs short.")
                return "contradiction", _score_from_claims(claim_a, claim_b, 0.92), reasons, "symbolic"
        if tokens_a and tokens_b:
            for first_group in COLOR_GROUPS:
                for second_group in COLOR_GROUPS:
                    if first_group is second_group:
                        continue
                    if _token_matches_group(tokens_a, first_group) and _token_matches_group(tokens_b, second_group):
                        reasons.append("Contradictory color description.")
                        return "contradiction", _score_from_claims(claim_a, claim_b, 0.9), reasons, "symbolic"
            if tokens_a & tokens_b:
                reasons.append("Shared appearance descriptor.")
                return "partial_agreement", _score_from_claims(claim_a, claim_b, 0.8), reasons, "symbolic"

    if relation_a == relation_b == "object_action":
        if claim_a.get("polarity") != claim_b.get("polarity") and _same_or_generic_object(value_a, value_b):
            reasons.append("One witness reports carrying the object while the other denies it.")
            return "contradiction", max(0.75, _score_from_claims(claim_a, claim_b, 1.0)), reasons, "symbolic"
        if _same_or_generic_object(value_a, value_b):
            reasons.append("Both claims support the same object interaction.")
            return "partial_agreement", _score_from_claims(claim_a, claim_b, 0.77), reasons, "symbolic"

    if relation_a == relation_b == "object_presence":
        pair_values = {_normalize(value_a), _normalize(value_b)}
        if "without_box" in pair_values and "box" in pair_values:
            reasons.append("One witness says there was a box while the other denies it.")
            return "contradiction", max(0.75, _score_from_claims(claim_a, claim_b, 1.0)), reasons, "symbolic"
        if "without_bag" in pair_values and any("حقيبة" in value or "شنطة" in value or value == "with_bag" for value in pair_values):
            reasons.append("One witness says there was a bag while the other denies it.")
            return "contradiction", max(0.75, _score_from_claims(claim_a, claim_b, 1.0)), reasons, "symbolic"
        if any("حقيبة" in value or "شنطة" in value for value in pair_values):
            dark_group = {"اسود", "أسود", "سوداء", "داكن", "داكنة", "غامق", "غامقة"}
            if _token_matches_group(_tokens(value_a), dark_group) and _token_matches_group(_tokens(value_b), dark_group):
                reasons.append("Both witnesses describe the same dark-colored bag.")
                return "agreement", _score_from_claims(claim_a, claim_b, 0.92), reasons, "symbolic"
        if pair_values == {"box"}:
            reasons.append("Both witnesses describe the same carried box.")
            return "agreement", _score_from_claims(claim_a, claim_b, 0.9), reasons, "symbolic"
        if _same_or_generic_object(value_a, value_b):
            reasons.append("Both witnesses describe the same carried bag.")
            return "partial_agreement", _score_from_claims(claim_a, claim_b, 0.9), reasons, "symbolic"

    if relation_a == relation_b == "vehicle":
        tokens_a = _tokens(value_a)
        tokens_b = _tokens(value_b)
        blue = {"ازرق", "أزرق", "زرقاء"}
        red = {"احمر", "أحمر", "حمراء"}
        if (_token_matches_group(tokens_a, blue) and _token_matches_group(tokens_b, red)) or (_token_matches_group(tokens_a, red) and _token_matches_group(tokens_b, blue)):
            reasons.append("Contradictory vehicle color description.")
            return "contradiction", _score_from_claims(claim_a, claim_b, 0.92), reasons, "symbolic"
        if any(token in tokens_a for token in {"سيارة", "مركبة"}) and any(token in tokens_b for token in {"سيارة", "مركبة"}):
            if tokens_a & tokens_b:
                reasons.append("Shared vehicle descriptor.")
                return "partial_agreement", _score_from_claims(claim_a, claim_b, 0.8), reasons, "symbolic"

    if pair["similarity"] >= 0.82 and claim_a.get("polarity") == claim_b.get("polarity") and relation_a == relation_b:
        reasons.append("High lexical overlap on the same aligned relation.")
        return "partial_agreement", _score_from_claims(claim_a, claim_b, 0.7), reasons, "symbolic"

    return "undetermined", 0.0, ["No decisive symbolic rule matched."], "symbolic"


# ══════════════════════════════════════════════════════════════════════════════
# Semantic Validator Layer (SVL)
# Adds sv_* flags to a pair dict before _classify_pair runs symbolic logic.
# The SVL never produces a final verdict — it only annotates comparability and
# confidence so that downstream guards can make better-calibrated decisions.
# ══════════════════════════════════════════════════════════════════════════════

def _classify_claim_type(claim: dict[str, Any]) -> str:
    """Classify a claim into a structural decision type using fields only."""
    if claim.get("negation_type") == "observation_negation":
        return "observation_gap"
    if claim.get("certainty") == "low" or claim.get("modality") in {"opinion", "hearsay", "inferred"}:
        return "inference/opinion"
    attribute = claim.get("attribute")
    if attribute in {"appearance", "appearance_color", "appearance_height", "vehicle_presence", "location", "object_location"}:
        return "description"
    if (
        _is_temporal_dimension(claim)
        or attribute in {"movement_direction", "movement_pace", "destination", "temporal"}
        or claim.get("relation_group") == "movement"
    ):
        return "sequence"
    return "core_fact"


def _sv_are_comparable(
    ca: dict[str, Any], cb: dict[str, Any], pair: dict[str, Any]
) -> tuple[str, str]:
    """
    Determine whether two claims are worth comparing at all.

    Returns (comparable, reason).  Does NOT look at text content — structural
    fields only.
    """
    type_a = _classify_claim_type(ca)
    type_b = _classify_claim_type(cb)

    if type_a in {"uncertainty", "observation"} and type_b in {"uncertainty", "observation"}:
        return False, "Both claims are uncertain or observational — not worth comparing."

    if (type_a == "temporal") != (type_b == "temporal"):
        return False, "Temporal claim paired with non-temporal claim — not comparable."

    if type_a != type_b and not _comparison_anchor_present(ca, cb):
        return (
            False,
            f"Claim types differ ({type_a} vs {type_b}) without a shared comparison anchor.",
        )

    return True, "Structurally comparable."


def _sv_are_comparable(
    ca: dict[str, Any], cb: dict[str, Any], pair: dict[str, Any]
) -> tuple[str, str]:
    """Return a structural comparability label and reason."""
    type_a = _classify_claim_type(ca)
    type_b = _classify_claim_type(cb)

    if type_a == type_b == "observation_gap":
        return "insufficient_comparability", "Both claims are observation gaps."

    if _is_temporal_dimension(ca) != _is_temporal_dimension(cb):
        return "insufficient_comparability", "Temporal claim paired with non-temporal claim."

    if "observation_gap" in {type_a, type_b}:
        if _comparison_anchor_present(ca, cb):
            return "unknown_observation", "Observation gap is anchored but not a factual denial."
        return "insufficient_comparability", "Observation gap without a shared comparison anchor."

    if type_a == type_b == "inference/opinion":
        return "insufficient_comparability", "Two inferred/opinion claims are not strong enough for comparison."

    if type_a == type_b == "core_fact" and not _comparison_anchor_present(ca, cb):
        return "partial", "Both claims are direct facts but the shared anchor is weak."

    if type_a == type_b == "sequence" and _is_temporal_dimension(ca) and _is_temporal_dimension(cb):
        if _same_semantic_attribute_for_final_verdict(ca, cb):
            return "full", "Both claims describe the same temporal/sequence dimension."
        return "partial", "Both claims describe the same temporal/sequence dimension."

    if type_a != type_b and not _comparison_anchor_present(ca, cb):
        return "insufficient_comparability", f"Claim types differ ({type_a} vs {type_b}) without a shared comparison anchor."

    if not _dimensionally_comparable(ca, cb):
        return "insufficient_comparability", "Claims are not structurally comparable."

    if _entity_anchor_present(ca, cb) and _same_semantic_attribute_for_final_verdict(ca, cb):
        return "full", "Entity and semantic attribute align."
    return "partial", "Claims are comparable through a weaker structural anchor."


def _sv_needs_model(pair: dict[str, Any], sv_flags: dict[str, Any]) -> bool:
    """
    Strict three-condition AND gate.  Returns True only when all of the
    following hold:
      1. Both claim strengths are below SV_LOW_CONFIDENCE_THRESHOLD.
      2. The pair is weakly comparable (sv_comparable True but no definitive anchor).
      3. No HARD exclusive value pair match exists (no strong symbolic anchor).
    """
    ca = pair["claim_a"]
    cb = pair["claim_b"]

    if (
        _claim_strength(ca) >= SV_LOW_CONFIDENCE_THRESHOLD
        or _claim_strength(cb) >= SV_LOW_CONFIDENCE_THRESHOLD
    ):
        return False

    if sv_flags.get("sv_comparability") == "insufficient_comparability" or not sv_flags.get("sv_comparable", False):
        return False

    if sv_flags.get("sv_comparability") == "full" or _comparison_anchor_present(ca, cb):
        return False

    attr_a = ca.get("attribute")
    attr_b = cb.get("attribute")
    if attr_a and attr_b and attr_a == attr_b:
        nv_a = ca.get("normalized_value")
        nv_b = cb.get("normalized_value")
        if nv_a and nv_b:
            for v1, v2 in EXCLUSIVE_VALUE_PAIRS_HARD.get(attr_a, []):
                if {nv_a, nv_b} == {v1, v2}:
                    return False

    return True


def _sv_model_call(pair: dict[str, Any]) -> dict[str, Any]:
    """
    Optional model-assisted comparability check using the existing NLI component.

    Allowed outputs:
      sv_model_comparable  — is this pair worth comparing?
      sv_model_weakness    — should the verdict be weakened?
      sv_model_reason      — explanation for the debug trace

    NOT allowed: final verdict, score, contradiction/agreement classification.
    Model result is purely advisory; callers decide what to do with it.
    """
    text_a = pair["claim_a"].get("original_text", "")
    text_b = pair["claim_b"].get("original_text", "")
    if len(text_a) < 8 or len(text_b) < 8:
        return {
            "sv_model_comparable": None,
            "sv_model_weakness": None,
            "sv_model_reason": "Text too short for model validation.",
        }

    nli_result = predict_nli(text_a, text_b)
    if not nli_result.get("available"):
        return {
            "sv_model_comparable": None,
            "sv_model_weakness": None,
            "sv_model_reason": nli_result.get("reason", "NLI unavailable."),
        }

    verdict = nli_result["verdict"]
    score = nli_result["score"]

    if verdict == "neutral":
        return {
            "sv_model_comparable": False,
            "sv_model_weakness": False,
            "sv_model_reason": "NLI: claims are not semantically related.",
        }
    if verdict == "contradiction":
        if score < SV_NLI_STRONG_THRESHOLD:
            return {
                "sv_model_comparable": True,
                "sv_model_weakness": True,
                "sv_model_reason": f"NLI: weak contradiction signal (score={score}) — suggests ambiguity.",
            }
        return {
            "sv_model_comparable": True,
            "sv_model_weakness": False,
            "sv_model_reason": f"NLI: strong contradiction signal (score={score}) — symbolic handles it.",
        }
    if verdict == "agreement":
        return {
            "sv_model_comparable": True,
            "sv_model_weakness": False,
            "sv_model_reason": f"NLI: agreement signal (score={score}).",
        }
    return {
        "sv_model_comparable": None,
        "sv_model_weakness": None,
        "sv_model_reason": f"NLI: unexpected verdict '{verdict}'.",
    }


def semantic_validator(pair: dict[str, Any]) -> None:
    """
    Annotate *pair* in-place with sv_* flags before symbolic logic runs.

    Flags written:
      sv_claim_type_a / sv_claim_type_b — fact | uncertainty | observation | temporal
      sv_comparable                      — True | False
      sv_comp_reason                     — human-readable comparability note
      sv_confidence                      — high | medium | low (based on claim strength)
      sv_suggestion                      — None | "downgrade" | "skip"
      sv_model_reason                    — populated only when model is invoked

    This function NEVER writes a verdict.
    """
    ca = pair["claim_a"]
    cb = pair["claim_b"]

    type_a = _classify_claim_type(ca)
    type_b = _classify_claim_type(cb)
    comparability, comp_reason = _sv_are_comparable(ca, cb, pair)
    comparable = comparability != "insufficient_comparability"

    strength_a = _claim_strength(ca)
    strength_b = _claim_strength(cb)
    avg_strength = (strength_a + strength_b) / 2.0
    if avg_strength >= 0.5:
        sv_confidence = "high"
    elif avg_strength >= SV_LOW_CONFIDENCE_THRESHOLD:
        sv_confidence = "medium"
    else:
        sv_confidence = "low"

    has_weak_type = type_a in {"inference/opinion", "observation_gap"} or type_b in {"inference/opinion", "observation_gap"}

    if comparability == "insufficient_comparability":
        sv_suggestion: str | None = "skip"
    elif comparability == "partial" and type_a == type_b == "core_fact" and sv_confidence == "high":
        sv_suggestion = None
    elif comparability == "unknown_observation" or has_weak_type or sv_confidence == "low" or comparability == "partial":
        sv_suggestion = "downgrade"
    else:
        sv_suggestion = None

    sv_flags: dict[str, Any] = {
        "sv_claim_type_a": type_a,
        "sv_claim_type_b": type_b,
        "sv_comparability": comparability,
        "sv_comparable": comparable,
        "sv_comp_reason": comp_reason,
        "sv_confidence": sv_confidence,
        "sv_suggestion": sv_suggestion,
        "sv_model_reason": None,
    }

    if _sv_needs_model(pair, sv_flags):
        model_result = _sv_model_call(pair)
        sv_flags["sv_model_reason"] = model_result.get("sv_model_reason")
        sv_model_comparable = model_result.get("sv_model_comparable")
        sv_model_weakness = model_result.get("sv_model_weakness")

        if sv_model_comparable is False:
            sv_flags["sv_comparable"] = False
            sv_flags["sv_suggestion"] = "skip"
        elif sv_model_weakness is True and sv_flags["sv_suggestion"] != "skip":
            sv_flags["sv_suggestion"] = "downgrade"

    pair.update(sv_flags)


def _nli_fallback(pair: dict[str, Any]) -> tuple[str, float, list[str], str]:
    if not _nli_candidate(pair):
        return "neutral", 0.0, [], "nli"
    text_a = pair["claim_a"]["original_text"]
    text_b = pair["claim_b"]["original_text"]
    if len(text_a) < 12 or len(text_b) < 12:
        return "neutral", 0.0, [], "nli"
    if pair["pair_weight"] < 0.25:
        return "neutral", 0.0, [], "nli"

    nli_result = predict_nli(text_a, text_b)
    if not nli_result.get("available"):
        return "neutral", 0.0, [nli_result.get("reason", "NLI unavailable.")], "nli"

    verdict = nli_result["verdict"]
    if verdict == "contradiction":
        score = _score_from_claims(pair["claim_a"], pair["claim_b"], max(0.55, nli_result["score"]), nli_only=True)
        return "possible_contradiction", score, ["NLI flagged contextual tension after symbolic rules were inconclusive."], "nli"
    if verdict == "agreement":
        score = _score_from_claims(pair["claim_a"], pair["claim_b"], max(0.52, nli_result["score"]), nli_only=True)
        return "agreement", score, ["NLI supports agreement after symbolic rules were inconclusive."], "nli"
    return "neutral", 0.0, [], "nli"


_OBJECT_PRESENCE_ABSENCE_MARKERS: tuple[str, ...] = (
    "without", "no_", "not_", "no ", "not ", "لا ", "لم ", "بدون", "ليس",
)

_OBJECT_PRESENCE_CANONICAL_KEYS: frozenset[str] = frozenset({"with_item", "without_item"})


def _resolve_object_presence_canonical(norm_val: str | None) -> str | None:
    if not norm_val:
        return norm_val
    if norm_val in _OBJECT_PRESENCE_CANONICAL_KEYS:
        return norm_val
    return "without_item" if any(m in norm_val for m in _OBJECT_PRESENCE_ABSENCE_MARKERS) else "with_item"


def _is_hard_object_presence_contradiction(pair: dict[str, Any]) -> bool:
    ca, cb = pair.get("claim_a", {}), pair.get("claim_b", {})
    if ca.get("attribute") not in OBJECT_PRESENCE_ATTRIBUTE_ALIASES:
        return False
    if cb.get("attribute") not in OBJECT_PRESENCE_ATTRIBUTE_ALIASES:
        return False
    resolved_a = _resolve_object_presence_canonical(ca.get("normalized_value"))
    resolved_b = _resolve_object_presence_canonical(cb.get("normalized_value"))
    return (resolved_a == "with_item" and resolved_b == "without_item") or \
           (resolved_a == "without_item" and resolved_b == "with_item")


def _is_hard_location_contradiction(pair: dict[str, Any]) -> bool:
    ca, cb = pair.get("claim_a", {}), pair.get("claim_b", {})
    if ca.get("attribute") != "location" or cb.get("attribute") != "location":
        return False
    norm_a = ca.get("normalized_value")
    norm_b = cb.get("normalized_value")
    hard_opposites = [("north", "south"), ("east", "west"), ("front", "back")]
    return any(
        (norm_a == left and norm_b == right) or (norm_a == right and norm_b == left)
        for left, right in hard_opposites
    )


def _classify_pair(pair: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    # Pre-Guard A: hard object_presence contradictions bypass SVL entirely.
    # with_item vs without_item is a structural logical impossibility — no
    # amount of claim uncertainty changes that.
    if _is_hard_object_presence_contradiction(pair):
        ca, cb = pair["claim_a"], pair["claim_b"]
        score = _score_from_claims(ca, cb, 0.85)
        reasons = ["Hard object_presence contradiction: with_item vs without_item is a logical impossibility."]
        result = _make_result(pair, "contradiction", score, reasons, "symbolic")
        debug = _make_debug_pair(pair, "contradiction", score, reasons, "symbolic", None)
        return result, debug

    # Pre-Guard B: hard location contradictions (north/south, front/back, east/west).
    if _is_hard_location_contradiction(pair):
        ca, cb = pair["claim_a"], pair["claim_b"]
        score = _score_from_claims(ca, cb, 0.9)
        reasons = [f"Opposite location directions: {ca.get('normalized_value')} vs {cb.get('normalized_value')}."]
        result = _make_result(pair, "contradiction", score, reasons, "symbolic")
        debug = _make_debug_pair(pair, "contradiction", score, reasons, "symbolic", None)
        return result, debug

    # ── SVL: annotate pair with semantic flags before any symbolic logic ──────
    semantic_validator(pair)

    # Guard A: skip pairs the SVL determined are not worth comparing
    if pair.get("sv_suggestion") == "skip":
        skip_reasons: list[str] = [
            pair.get("sv_comp_reason") or "Semantic validator: claims not comparable."
        ]
        if pair.get("sv_model_reason"):
            skip_reasons.append(pair["sv_model_reason"])
        return None, _make_debug_pair(pair, "insufficient_comparability", 0.0, skip_reasons, "semantic_validator", "sv_filtered")

    verdict, score, reasons, evidence = _symbolic_compare(pair)
    stage = "symbolic"

    # Guard C: NLI verification for symbolic agreements.
    # The symbolic engine can match two claims as "agreement" based on axis/relation/value
    # alone, but if the claims are actually about different events, NLI will return neutral.
    if verdict == "agreement" and evidence == "symbolic":
        _nli_verify = predict_nli(
            pair["claim_a"].get("original_text", pair["claim_a"].get("text", "")),
            pair["claim_b"].get("original_text", pair["claim_b"].get("text", "")),
        )
        if _nli_verify.get("available") and _nli_verify.get("verdict") != "agreement":
            verdict = "neutral"
            score = 0.0
            reasons = list(reasons) + ["NLI verification: claims are not semantically equivalent — agreement blocked."]

    # Guard B: downgrade contradiction when SVL signals weak claim types.
    # Only fires when sv_suggestion == "downgrade" AND symbolic returned a hard
    # contradiction.  Strong symbolic contradictions (both claims "fact", strong
    # anchor) never reach this guard because semantic_validator sets
    # sv_suggestion = None for them.
    # Exception: object_presence hard contradictions (with_item vs without_item)
    # are structural facts — SVL is not permitted to soften them.
    if pair.get("sv_suggestion") == "downgrade" and verdict == "contradiction":
        _is_object_presence_hard = (
            pair["claim_a"].get("attribute") in OBJECT_PRESENCE_ATTRIBUTE_ALIASES
            and pair["claim_b"].get("attribute") in OBJECT_PRESENCE_ATTRIBUTE_ALIASES
        )
        if not _is_object_presence_hard:
            verdict = "possible_contradiction"
            score = min(score, FINAL_CONTRADICTION_THRESHOLD - 0.001)
            sv_reason = (
                pair.get("sv_model_reason")
                or "Semantic validator: weak claim types reduce confidence in direct contradiction."
            )
            reasons = list(reasons) + [sv_reason]

    if verdict == "undetermined":
        verdict, score, reasons, evidence = _nli_fallback(pair)
        stage = "nli" if verdict != "neutral" else "filtered"
    if pair.get("sv_comparability") == "unknown_observation":
        reasons = reasons + ["Observation-gap claims do not directly confirm or deny the factual event."]
        return None, _make_debug_pair(pair, "unknown_observation", 0.0, reasons, evidence, stage)
    if _is_temporal_dimension(pair["claim_a"]) != _is_temporal_dimension(pair["claim_b"]):
        reasons = reasons + ["Temporal/arrival claims are not comparable to event/action claims."]
        return None, _make_debug_pair(pair, "insufficient_comparability", 0.0, reasons, evidence, stage)
    uncertain_a = _is_uncertainty_claim(pair["claim_a"])
    uncertain_b = _is_uncertainty_claim(pair["claim_b"])
    aligned = _comparison_anchor_present(pair["claim_a"], pair["claim_b"])
    if uncertain_a and uncertain_b:
        verdict = "neutral"
        score = 0.0
        reasons = reasons + ["Both claims are uncertain/observational, so they are not classified as contradiction or agreement."]
    elif uncertain_a != uncertain_b and verdict != "neutral":
        if aligned:
            verdict = "possible_contradiction"
            score = min(score, FINAL_CONTRADICTION_THRESHOLD - 0.001)
            reasons = reasons + ["Uncertain/observational claim versus factual assertion cannot be agreement or direct contradiction."]
        else:
            verdict = "neutral"
            score = 0.0
            reasons = reasons + ["Uncertain/observational claim without strong alignment is neutral."]
    if (
        pair["claim_a"].get("attribute")
        and pair["claim_a"].get("attribute") == pair["claim_b"].get("attribute")
        and pair["claim_a"].get("polarity") != pair["claim_b"].get("polarity")
        and _entities_compatible(pair["claim_a"].get("entity", ""), pair["claim_b"].get("entity", ""))
        and "factual_negation" in {pair["claim_a"].get("negation_type"), pair["claim_b"].get("negation_type")}
        and "observation_negation" not in {pair["claim_a"].get("negation_type"), pair["claim_b"].get("negation_type")}
        and not uncertain_a
        and not uncertain_b
    ):
        verdict = "contradiction"
    if verdict == "contradiction" and (
        pair["claim_a"].get("negation_type") == "observation_negation"
        or pair["claim_b"].get("negation_type") == "observation_negation"
    ):
        if _comparison_anchor_present(pair["claim_a"], pair["claim_b"]):
            verdict = "possible_contradiction"
            score = min(score, FINAL_CONTRADICTION_THRESHOLD - 0.001)
            reasons = reasons + ["Observation negation is not factual negation, so direct contradiction is downgraded."]
        else:
            verdict = "neutral"
            score = 0.0
            reasons = reasons + ["Observation negation without strong alignment is neutral."]
    if verdict == "agreement" and (
        pair["claim_a"].get("negation_type") == "observation_negation"
        or pair["claim_b"].get("negation_type") == "observation_negation"
    ):
        if _comparison_anchor_present(pair["claim_a"], pair["claim_b"]):
            verdict = "possible_contradiction"
            score = min(score, FINAL_CONTRADICTION_THRESHOLD - 0.001)
            reasons = reasons + ["Observation negation versus assertion cannot be treated as agreement."]
        else:
            verdict = "neutral"
            score = 0.0
            reasons = reasons + ["Observation negation without strong alignment is neutral."]
    if verdict == "neutral" or score < MIN_SIGNAL_THRESHOLD:
        return None, _make_debug_pair(pair, "neutral", score, reasons, evidence, stage)

    if verdict == "contradiction" and score < FINAL_CONTRADICTION_THRESHOLD:
        verdict = "possible_contradiction" if score >= FINAL_POSSIBLE_THRESHOLD else "neutral"
    elif verdict == "possible_contradiction":
        if score >= FINAL_CONTRADICTION_THRESHOLD:
            verdict = "contradiction"
        elif score < FINAL_POSSIBLE_THRESHOLD:
            verdict = "neutral"
    elif verdict in {"agreement", "partial_agreement", "sequence_support"} and score < FINAL_AGREEMENT_THRESHOLD:
        verdict = "neutral"

    verdict_allowed, guard_reason = _final_verdict_guard(pair["claim_a"], pair["claim_b"], verdict)
    if not verdict_allowed:
        reasons = reasons + [guard_reason] if guard_reason else reasons
        verdict = "neutral"
        score = 0.0

    gated_verdict, gate_reason = _apply_evidence_confidence_gate(pair, verdict)
    if gated_verdict != verdict:
        reasons = reasons + [gate_reason] if gate_reason else reasons
        verdict = gated_verdict
        if verdict == "neutral":
            score = 0.0
        elif verdict == "possible_contradiction":
            score = min(score, FINAL_CONTRADICTION_THRESHOLD - 0.001)

    if verdict == "neutral":
        return None, _make_debug_pair(pair, "neutral", score, reasons, evidence, stage)
    if verdict == "possible_contradiction" and score >= FINAL_CONTRADICTION_THRESHOLD:
        verdict = "contradiction"
        verdict_allowed, guard_reason = _final_verdict_guard(pair["claim_a"], pair["claim_b"], verdict)
        if not verdict_allowed:
            reasons = reasons + [guard_reason] if guard_reason else reasons
            return None, _make_debug_pair(pair, "neutral", 0.0, reasons, evidence, stage)
    result = _make_result(pair, verdict, score, reasons, evidence)
    return result, _make_debug_pair(pair, verdict, score, reasons, evidence, stage)


def _save_debug_artifacts(payload: dict[str, Any], path: str | None = None) -> str:
    debug_path = path or OUTPUT_DIR + "\\debug_case.json"
    with open(debug_path, "w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, ensure_ascii=False, indent=2)
    return debug_path


def _pair_result_key(result: dict[str, Any]) -> tuple[str, str, str, str, str]:
    witness_a, witness_b = sorted((result["witness_a"], result["witness_b"]))
    relation = result["claim_a"].get("relation", "")
    value_a = _normalize(result["claim_a"].get("value", ""))
    value_b = _normalize(result["claim_b"].get("value", ""))
    return (witness_a, witness_b, relation, value_a, value_b)


def _deduplicate_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best_by_key: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for result in results:
        key = _pair_result_key(result)
        existing = best_by_key.get(key)
        if existing is None or result["final"]["final_score"] > existing["final"]["final_score"]:
            best_by_key[key] = result
    return list(best_by_key.values())


def build_consensus_clusters(
    witness_claims: dict[str, list[dict[str, Any]]],
) -> dict[tuple, dict[str, Any]]:
    """
    Cluster enriched claims by (entity, attribute, event_tag).
    Within each cluster sub-group by (normalized_value, polarity).

    Only attributes that belong to HARD_CONSENSUS_ATTRIBUTES or
    SOFT_CONSENSUS_ATTRIBUTES are considered — everything else is left to the
    symbolic layer.

    Returns a dict keyed by (entity, attribute, event_tag) tuples.
    Each value describes the groups, majority, and minority inside that cluster.
    """
    raw: dict[tuple, dict[tuple, set[str]]] = defaultdict(lambda: defaultdict(set))

    for witness_id, claims in witness_claims.items():
        for claim in claims:
            attr = claim.get("attribute")
            if not attr:
                continue
            if _classify_claim_type(claim) in {"observation_gap", "inference/opinion"}:
                continue
            if attr not in HARD_CONSENSUS_ATTRIBUTES and attr not in SOFT_CONSENSUS_ATTRIBUTES:
                continue
            nv = claim.get("normalized_value")
            if not nv:
                continue
            cluster_key = (
                claim.get("entity", "unknown"),
                attr,
                claim.get("event_tag", "general"),
            )
            group_key = (nv, claim.get("polarity", "positive"))
            raw[cluster_key][group_key].add(witness_id)

    result: dict[tuple, dict[str, Any]] = {}
    for cluster_key, groups in raw.items():
        entity, attr, event_tag = cluster_key
        sorted_groups = sorted(groups.items(), key=lambda x: len(x[1]), reverse=True)
        majority_gk, majority_ws = sorted_groups[0]
        minority = [(gk, ws) for gk, ws in sorted_groups[1:] if ws]
        total_ws = sum(len(ws) for _, ws in sorted_groups)
        result[cluster_key] = {
            "entity": entity,
            "attribute": attr,
            "event_tag": event_tag,
            "tier": "hard" if attr in HARD_CONSENSUS_ATTRIBUTES else "soft",
            "groups": {
                f"{gk[0]}|{gk[1]}": sorted(ws)
                for gk, ws in sorted_groups
            },
            "majority_group": {
                "normalized_value": majority_gk[0],
                "polarity": majority_gk[1],
                "witnesses": sorted(majority_ws),
            },
            "minority_groups": [
                {
                    "normalized_value": gk[0],
                    "polarity": gk[1],
                    "witnesses": sorted(ws),
                }
                for gk, ws in minority
            ],
            "has_disagreement": len(minority) > 0,
            "total_witnesses_in_cluster": total_ws,
        }
    return result


def compute_consensus_scores(
    clusters: dict[tuple, dict[str, Any]],
    witness_ids: list[str],
) -> tuple[dict[str, float | None], dict[str, list[dict[str, Any]]]]:
    """
    Compute per-witness consensus scores from cluster data.

    Algorithm
    ─────────
    For every contested cluster that has a clear majority (ratio > 0.5):
      • tier_weight = CONSENSUS_TIER_WEIGHTS[attribute]   (1.0 HARD, 0.4 SOFT)
      • minority witnesses: penalty += tier_weight * majority_ratio
      • all witnesses in the cluster: participation_count += 1

    consensus_score = max(0,  1  −  penalty_total / participation_count)

    Because the tier_weight appears in both numerator (penalty) and is also the
    weight of the denominator cluster, a HARD minority always scores lower than
    a SOFT minority at the same majority_ratio:
        HARD minority (single cluster):  1 − 1.0 × r  <  1 − 0.4 × r

    Returns
    ───────
    scores  : {witness_id → float | None}
              None means the witness participated in no contested cluster and
              the caller should fall back to pairwise_score.
    debug   : {witness_id → [per-cluster penalty/majority entries]}
    """
    penalties: dict[str, float] = defaultdict(float)
    participation: dict[str, int] = defaultdict(int)
    debug_out: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for cluster_key, cluster in clusters.items():
        if not cluster["has_disagreement"]:
            continue
        attr = cluster["attribute"]
        tier_weight = CONSENSUS_TIER_WEIGHTS.get(attr, 0.0)
        if tier_weight == 0.0:
            continue

        total = cluster["total_witnesses_in_cluster"]
        majority_ws = set(cluster["majority_group"]["witnesses"])
        majority_ratio = len(majority_ws) / total if total > 0 else 0.0

        # Only act on a clear majority so 2-witness ties produce no signal
        if majority_ratio <= 0.5:
            continue

        all_in_cluster: set[str] = set(majority_ws)
        for mg in cluster["minority_groups"]:
            all_in_cluster.update(mg["witnesses"])

        minority_value_map = {
            wid: f"{mg['normalized_value']}|{mg['polarity']}"
            for mg in cluster["minority_groups"]
            for wid in mg["witnesses"]
        }

        for wid in all_in_cluster:
            participation[wid] += 1
            in_minority = wid not in majority_ws
            if in_minority:
                pen = tier_weight * majority_ratio
                penalties[wid] += pen
            debug_out[wid].append({
                "cluster_key": cluster_key,
                "attribute": attr,
                "tier": cluster["tier"],
                "role": "minority" if in_minority else "majority",
                "witness_value": minority_value_map.get(wid, f"{cluster['majority_group']['normalized_value']}|{cluster['majority_group']['polarity']}"),
                "majority_value": f"{cluster['majority_group']['normalized_value']}|{cluster['majority_group']['polarity']}",
                "majority_ratio": round(majority_ratio, 3),
                "penalty": round(tier_weight * majority_ratio if in_minority else 0.0, 4),
            })

    scores: dict[str, float | None] = {}
    for wid in witness_ids:
        n = participation.get(wid, 0)
        if n == 0:
            scores[wid] = None  # no contested cluster → caller falls back to pairwise
        else:
            p = penalties.get(wid, 0.0)
            scores[wid] = round(max(0.0, 1.0 - p / n), 3)

    return scores, {k: v for k, v in debug_out.items()}


def _aggregate_witness_scores(
    results: list[dict[str, Any]],
    witness_ids: list[str],
    consensus_scores: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """
    Combine pairwise comparison results with consensus scores.

    final_consistency_score = 0.4 × pairwise_score + 0.6 × consensus_score

    When a witness has no consensus signal (None), the final score equals the
    pairwise score so the old single-layer behaviour is preserved.
    """
    per_witness: dict[str, dict[str, Any]] = {
        witness_id: {
            "witness_id": witness_id,
            "contradictions": 0,
            "possible": 0,
            "agreements": 0,
            "partial_agreements": 0,
            "sequence_support": 0,
            "contradiction_weight": 0.0,
            "agreement_weight": 0.0,
            "total_comparisons": 0,
        }
        for witness_id in witness_ids
    }

    for result in results:
        verdict = result["final"]["verdict"]
        score = result["final"]["final_score"]
        event_weight = max(
            IMPORTANT_EVENT_TAGS.get(result["claim_a"].get("event_tag"), 1.0),
            IMPORTANT_EVENT_TAGS.get(result["claim_b"].get("event_tag"), 1.0),
        )
        for witness_id in (result["witness_a"], result["witness_b"]):
            entry = per_witness[witness_id]
            entry["total_comparisons"] += 1
            if verdict == "contradiction":
                entry["contradictions"] += 1
                entry["contradiction_weight"] += score * event_weight
            elif verdict == "possible_contradiction":
                entry["possible"] += 1
                entry["contradiction_weight"] += score * 0.6 * event_weight
            elif verdict == "agreement":
                entry["agreements"] += 1
                entry["agreement_weight"] += score
            elif verdict == "partial_agreement":
                entry["partial_agreements"] += 1
                entry["agreement_weight"] += score * 0.7
            elif verdict == "sequence_support":
                entry["sequence_support"] += 1
                entry["agreement_weight"] += score * 0.55

    output: dict[str, Any] = {}
    cs_map = consensus_scores or {}

    for witness_id, entry in per_witness.items():
        denominator = entry["agreement_weight"] + entry["contradiction_weight"] + 0.25
        pairwise = round(
            max(0.0, min(1.0, entry["agreement_weight"] / denominator if denominator else 1.0)),
            3,
        )
        cs = cs_map.get(witness_id)
        if cs is None:
            # No consensus signal for this witness — pairwise is the only source
            consensus = pairwise
            final = pairwise
        else:
            consensus = cs
            final = round(0.4 * pairwise + 0.6 * consensus, 3)
            final = max(0.0, min(1.0, final))

        output[witness_id] = {
            **entry,
            "pairwise_score": round(pairwise, 2),
            "consensus_score": round(consensus, 2),
            "consistency_score": round(final, 2),          # backward-compat alias
            "final_consistency_score": round(final, 2),
            "reliability_label": get_reliability_label(final),
            "contradiction_weight": round(entry["contradiction_weight"], 3),
            "agreement_weight": round(entry["agreement_weight"], 3),
        }
    return output


def _detect_outlier(witness_scores: dict[str, Any]) -> dict[str, Any]:
    ranked = sorted(witness_scores.values(), key=lambda item: item["consistency_score"])
    candidate = ranked[0]
    next_score = ranked[1]["consistency_score"] if len(ranked) > 1 else candidate["consistency_score"]
    gap = round(next_score - candidate["consistency_score"], 2)
    return {
        "witness_id": candidate["witness_id"],
        "consistency_score": candidate["consistency_score"],
        "reliability_label": candidate["reliability_label"],
        "gap_from_next": gap,
        "is_significant": gap >= 0.15,
    }


def _relabel_inconclusive_witnesses(
    witness_scores: dict[str, Any],
    witness_claims: dict[str, list[dict[str, Any]]],
) -> None:
    for witness_id, score_entry in witness_scores.items():
        claims = witness_claims.get(witness_id, [])
        if not claims:
            continue

        weak_claims = 0
        for claim in claims:
            if (
                _is_temporal_dimension(claim)
                or claim.get("negation_type") == "observation_negation"
                or _is_uncertainty_claim(claim)
            ):
                weak_claims += 1

        mostly_weak = weak_claims / len(claims) >= 0.6
        few_claims = len(claims) <= 2
        has_no_strong_contradictions = score_entry.get("contradictions", 0) == 0

        if has_no_strong_contradictions and (few_claims or mostly_weak):
            score_entry["reliability_label"] = "غير حاسم"


def analyze_case(witnesses_text: dict[str, str], debug: bool = False, debug_path: str | None = None) -> dict[str, Any]:
    witness_claims: dict[str, list[dict[str, Any]]] = {}
    ignored_uncertain_claims: list[dict[str, Any]] = []

    for witness_id, testimony in witnesses_text.items():
        processed = process_testimony(testimony, witness_id=witness_id)
        witness_claims[witness_id] = processed["claims"]
        for claim in processed["claims"]:
            if claim["certainty"] == "low" and claim["modality"] in {"opinion", "hearsay"}:
                ignored_uncertain_claims.append(claim)

    aligned_pairs = align_all_witnesses(witness_claims)
    pair_results: list[dict[str, Any]] = []
    debug_pairs: list[dict[str, Any]] = []
    seen_per_pair: dict[tuple[str, str], set[str]] = defaultdict(set)

    for pair in aligned_pairs:
        witness_pair = tuple(sorted((pair["witness_a"], pair["witness_b"])))
        claim_key_a = pair["claim_a"]["claim_id"]
        claim_key_b = pair["claim_b"]["claim_id"]
        dedupe_key = f"{claim_key_a}|{claim_key_b}"
        if dedupe_key in seen_per_pair[witness_pair]:
            continue
        result, debug_pair = _classify_pair(pair)
        debug_pairs.append(debug_pair)
        if result is None:
            continue
        seen_per_pair[witness_pair].add(dedupe_key)
        pair_results.append(result)

    pair_results = _deduplicate_results(pair_results)

    contradictions = [result for result in pair_results if result["final"]["verdict"] == "contradiction"]
    possible = [result for result in pair_results if result["final"]["verdict"] == "possible_contradiction"]
    agreements = [result for result in pair_results if result["final"]["verdict"] == "agreement"]
    partial_agreements = [result for result in pair_results if result["final"]["verdict"] == "partial_agreement"]
    sequence_support = [result for result in pair_results if result["final"]["verdict"] == "sequence_support"]
    nli_calls = sum(1 for item in debug_pairs if item["stage"] == "nli")
    nli_filtered = sum(1 for item in debug_pairs if item["stage"] == "filtered")
    symbolic_decisions = sum(1 for item in debug_pairs if item["stage"] == "symbolic")

    # ── Consensus / outlier layer ─────────────────────────────────────────────
    consensus_clusters = build_consensus_clusters(witness_claims)
    consensus_scores, consensus_penalties = compute_consensus_scores(
        consensus_clusters, list(witness_claims.keys())
    )
    witness_scores = _aggregate_witness_scores(
        pair_results, list(witness_claims.keys()), consensus_scores=consensus_scores
    )
    _relabel_inconclusive_witnesses(witness_scores, witness_claims)
    outlier = _detect_outlier(witness_scores)
    nli_status = get_nli_status()

    # Serialise cluster keys (tuples → strings) for JSON compatibility
    clusters_serialisable = {str(k): v for k, v in consensus_clusters.items()}

    report = {
        "summary": {
            "total_witnesses": len(witness_claims),
            "total_claims": sum(len(claims) for claims in witness_claims.values()),
            "total_pairs": len(pair_results),
            "contradictions": len(contradictions),
            "possible": len(possible),
            "agreements": len(agreements),
            "partial_agreements": len(partial_agreements),
            "sequence_support": len(sequence_support),
            "nli_calls": nli_calls,
            "nli_filtered": nli_filtered,
            "symbolic_decisions": symbolic_decisions,
            "ignored_uncertain_claims": len(ignored_uncertain_claims),
        },
        "witness_scores": witness_scores,
        "outlier": outlier,
        "contradictions": contradictions,
        "possible": possible,
        "agreements": agreements,
        "partial_agreements": partial_agreements,
        "sequence_support": sequence_support,
        "ignored_uncertain_claims": ignored_uncertain_claims,
        "all_results": pair_results,
        "witness_claims": witness_claims,
        "nli_status": nli_status,
        # ── Consensus debug fields (always present) ───────────────────────────
        "consensus_clusters": clusters_serialisable,
        "witness_consensus_penalties": consensus_penalties,
    }
    if debug:
        debug_payload = {
            "witnesses_text": witnesses_text,
            "extracted_claims": witness_claims,
            "aligned_claim_pairs": aligned_pairs,
            "pair_decisions": debug_pairs,
            "summary": report["summary"],
            "outlier": report["outlier"],
            "consensus_clusters": clusters_serialisable,
            "witness_consensus_penalties": consensus_penalties,
        }
        report["debug_path"] = _save_debug_artifacts(debug_payload, debug_path)
    return report
