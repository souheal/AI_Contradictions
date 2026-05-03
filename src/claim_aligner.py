"""Claim alignment based on subject, relation groups, and compatible axes."""

from __future__ import annotations

import difflib
from typing import Any


AXIS_COMPATIBILITY = {
    "appearance": {"appearance", "clothing", "identity"},
    "clothing": {"clothing", "appearance"},
    "driver_behavior": {"driver_behavior"},
    "time": {"time", "sequence"},
    "location": {"location", "movement"},
    "movement": {"movement", "location", "speed"},
    "speed": {"speed", "movement"},
    "payment": {"payment", "intent", "theft_attempt"},
    "object": {"object", "action", "theft_attempt"},
    "vehicle": {"vehicle"},
    "action": {"action", "object"},
    "intent": {"intent", "theft_attempt", "payment"},
    "employee_response": {"employee_response", "theft_attempt", "payment"},
    "theft_attempt": {"theft_attempt", "intent", "payment", "object"},
    "general": {"general"},
}

RELATION_COMPATIBILITY = {
    "collision": {"collision", "fall"},
    "fall": {"fall", "collision"},
    "driver_behavior": {"driver_behavior"},
    "payment_status": {"payment_status", "payment_context"},
    "payment_context": {"payment_status", "payment_context"},
    "concealment": {"concealment", "object_action", "object_presence"},
    "object_presence": {"object_presence", "concealment"},
    "movement_target": {"movement_target", "movement_state", "location"},
    "movement_state": {"movement_target", "movement_state", "location"},
    "speed": {"speed", "movement_state", "movement_target"},
    "theft_attempt": {"theft_attempt", "intent", "payment_status", "concealment"},
    "intent": {"intent", "theft_attempt", "payment_context"},
    "location": {"location", "movement_target", "movement_state"},
    "vehicle": {"vehicle"},
    "clothing": {"clothing"},
}

EVENT_TAG_COMPATIBILITY = {
    "collision": {"collision", "fall"},
    "fall": {"fall", "collision"},
    "driver_behavior": {"driver_behavior"},
    "movement": {"movement"},
    "vehicle": {"vehicle"},
    "object": {"object", "theft"},
    "payment": {"payment", "theft", "employee_response"},
    "theft": {"theft", "object", "payment", "employee_response"},
    "employee_response": {"employee_response", "payment", "theft"},
    "appearance": {"appearance"},
    "location": {"location"},
    "time": {"time"},
    "general": {"general"},
}

SUBJECT_ALIASES = {
    "suspect": {"suspect", "person", "man", "المشتبه", "الرجل", "الشخص", "المتهم", "السارق"},
    "employee": {"employee", "الموظف", "البائع", "الحارس", "الكاشير"},
    "victim": {"victim", "المجني", "الضحية"},
    "witness": {"witness", "انا", "الشاهد"},
}

DESCRIPTION_ATTRIBUTES = {
    "appearance",
    "appearance_color",
    "appearance_height",
    "vehicle_presence",
    "location",
    "object_location",
}

SEQUENCE_ATTRIBUTES = {
    "movement_direction",
    "movement_pace",
    "destination",
    "temporal",
}


def _same_subject(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_subject = left.get("subject", "")
    right_subject = right.get("subject", "")
    if left_subject == right_subject:
        return True
    for aliases in SUBJECT_ALIASES.values():
        if left_subject in aliases and right_subject in aliases:
            return True
    return False


def _claim_type(claim: dict[str, Any]) -> str:
    if claim.get("negation_type") == "observation_negation":
        return "observation_gap"
    if claim.get("certainty") == "low" or claim.get("modality") in {"opinion", "hearsay", "inferred"}:
        return "inference/opinion"
    attribute = claim.get("attribute")
    if attribute in DESCRIPTION_ATTRIBUTES:
        return "description"
    if (
        attribute in SEQUENCE_ATTRIBUTES
        or claim.get("relation_group") == "movement"
        or claim.get("axis") == "time"
        or claim.get("relation") == "time"
    ):
        return "sequence"
    return "core_fact"


def _axis_compatible(left_axis: str, right_axis: str) -> bool:
    return right_axis in AXIS_COMPATIBILITY.get(left_axis, {left_axis}) or left_axis in AXIS_COMPATIBILITY.get(right_axis, {right_axis})


def _relation_compatible(left_relation: str, right_relation: str) -> bool:
    if left_relation == right_relation:
        return True
    return right_relation in RELATION_COMPATIBILITY.get(left_relation, set()) or left_relation in RELATION_COMPATIBILITY.get(right_relation, set())


def _event_tags_compatible(left_tag: str, right_tag: str) -> bool:
    if left_tag == right_tag:
        return True
    return right_tag in EVENT_TAG_COMPATIBILITY.get(left_tag, set()) or left_tag in EVENT_TAG_COMPATIBILITY.get(right_tag, set())


def _similarity(left: str, right: str) -> float:
    return difflib.SequenceMatcher(None, left, right).ratio()


def _norm(text: Any) -> str:
    return str(text or "").strip().lower()


def _parts(text: Any) -> set[str]:
    normalized = _norm(text)
    return {part for part in normalized.replace("_", " ").split() if part}


def _attributes_close(left_attr: str | None, right_attr: str | None) -> bool:
    if not left_attr or not right_attr:
        return False
    if _norm(left_attr) == _norm(right_attr):
        return True
    return bool(_parts(left_attr) & _parts(right_attr))


def _same_dimension_family(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_group = left.get("relation_group")
    right_group = right.get("relation_group")
    left_entity = left.get("entity")
    right_entity = right.get("entity")
    if not left_group or not right_group or left_group != right_group:
        return False
    if left_entity and right_entity and left_entity == right_entity:
        return True
    left_relation = left.get("relation", "general_action")
    right_relation = right.get("relation", "general_action")
    return _relation_compatible(left_relation, right_relation)


def _normalized_value_overlap(left_value: Any, right_value: Any) -> bool:
    if not left_value or not right_value:
        return False
    norm_left = _norm(left_value)
    norm_right = _norm(right_value)
    if norm_left == norm_right:
        return True
    if norm_left in norm_right or norm_right in norm_left:
        return True
    left_parts = _parts(left_value)
    right_parts = _parts(right_value)
    return bool(left_parts and right_parts and left_parts & right_parts)


def _dimensionally_aligned(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return (
        _attributes_close(left.get("attribute"), right.get("attribute"))
        or _same_dimension_family(left, right)
        or _normalized_value_overlap(left.get("normalized_value"), right.get("normalized_value"))
    )


def _entity_compatible(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_entity = left.get("entity")
    right_entity = right.get("entity")
    if not left_entity or not right_entity:
        return False
    return left_entity == right_entity


def _comparability(left: dict[str, Any], right: dict[str, Any]) -> tuple[str, str]:
    left_type = _claim_type(left)
    right_type = _claim_type(right)
    has_anchor = (
        _attributes_close(left.get("attribute"), right.get("attribute"))
        or _normalized_value_overlap(left.get("normalized_value"), right.get("normalized_value"))
        or _same_dimension_family(left, right)
    )

    if not _same_subject(left, right):
        return "insufficient_comparability", "Different subjects."
    if not _event_tags_compatible(left.get("event_tag", left.get("axis", "general")), right.get("event_tag", right.get("axis", "general"))):
        return "insufficient_comparability", "Incompatible event tags."
    if not _axis_compatible(left.get("axis", "general"), right.get("axis", "general")):
        return "insufficient_comparability", "Incompatible axes."
    if left_type == "observation_gap" and right_type == "observation_gap":
        return "insufficient_comparability", "Two observation gaps do not establish a comparable event."
    if "observation_gap" in {left_type, right_type}:
        if has_anchor:
            return "unknown_observation", "Observation gap anchored to a factual claim."
        return "insufficient_comparability", "Observation gap without a shared anchor."
    if left_type == "inference/opinion" and right_type == "inference/opinion" and not has_anchor:
        return "insufficient_comparability", "Two weak inferred claims without a shared anchor."
    if _dimensionally_aligned(left, right):
        if _entity_compatible(left, right) and _attributes_close(left.get("attribute"), right.get("attribute")):
            return "full", "Entity and semantic attribute align."
        return "partial", "Claims align structurally but not on every anchor."
    return "insufficient_comparability", "No structural comparison anchor."


def _claim_weight(claim: dict[str, Any]) -> float:
    certainty_weight = {"high": 1.0, "medium": 0.7, "low": 0.4}.get(claim.get("certainty", "medium"), 0.7)
    modality_weight = {
        "observed": 1.0,
        "unknown": 0.85,
        "inferred": 0.65,
        "opinion": 0.45,
        "hearsay": 0.35,
    }.get(claim.get("modality", "unknown"), 0.75)
    return round(certainty_weight * modality_weight, 3)


def align_claims(claims_a: list[dict[str, Any]], claims_b: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for claim_a in claims_a:
        for claim_b in claims_b:
            event_tag_a = claim_a.get("event_tag", claim_a.get("axis", "general"))
            event_tag_b = claim_b.get("event_tag", claim_b.get("axis", "general"))
            claim_type_a = _claim_type(claim_a)
            claim_type_b = _claim_type(claim_b)
            comparability, alignment_reason = _comparability(claim_a, claim_b)
            if comparability == "insufficient_comparability":
                continue
            relation_a = claim_a.get("relation", "general_action")
            relation_b = claim_b.get("relation", "general_action")
            relation_compatible = _relation_compatible(relation_a, relation_b)
            if not relation_compatible and comparability == "full":
                if _similarity(claim_a["normalized_text"], claim_b["normalized_text"]) < 0.7:
                    continue

            pair_weight = min(_claim_weight(claim_a), _claim_weight(claim_b))
            if pair_weight <= 0.18:
                continue

            similarity = max(
                _similarity(claim_a.get("value", ""), claim_b.get("value", "")),
                _similarity(claim_a["normalized_text"], claim_b["normalized_text"]),
            )
            pairs.append(
                {
                    "claim_a": claim_a,
                    "claim_b": claim_b,
                    "axis": claim_a.get("axis", "general"),
                    "pair_weight": pair_weight,
                    "similarity": round(similarity, 3),
                    "relation_match": relation_a == relation_b,
                    "relation_compatible": relation_compatible,
                    "event_tag_match": event_tag_a == event_tag_b,
                    "event_tag_compatible": True,
                    "nli_allowed": relation_compatible and _axis_compatible(claim_a.get("axis", "general"), claim_b.get("axis", "general")) and event_tag_a == event_tag_b,
                    "should_compare": True,
                    "claim_type_a": claim_type_a,
                    "claim_type_b": claim_type_b,
                    "comparability": comparability,
                    "alignment_reason": alignment_reason,
                }
            )
    pairs.sort(key=lambda item: (item["pair_weight"], item["similarity"]), reverse=True)
    return pairs


def align_all_witnesses(witness_claims: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    witness_ids = list(witness_claims.keys())
    all_pairs: list[dict[str, Any]] = []
    for left_index, witness_a in enumerate(witness_ids):
        for witness_b in witness_ids[left_index + 1 :]:
            for pair in align_claims(witness_claims[witness_a], witness_claims[witness_b]):
                pair["witness_a"] = witness_a
                pair["witness_b"] = witness_b
                all_pairs.append(pair)
    return all_pairs
