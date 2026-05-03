"""
General structural tests for the dimension-compatibility guard.

Tests STRUCTURAL properties only — no hardcoded Arabic sentences or specific
scenarios.  A claim is represented by its (relation_group, movement_subtype,
attribute, event_tag) fields; the guard must be derivable from those alone.
"""

from __future__ import annotations

import unittest

from src.claim_aligner import align_claims
from src.contradiction_engine import (
    _classify_pair,
    _dimensions_compatible,
    _is_confident_agreement,
    _is_confident_contradiction,
    _is_meaningful_possible,
    _refined_subtype,
    _symbolic_compare,
)


# ── Minimal claim factory ─────────────────────────────────────────────────────

def _claim(
    *,
    relation_group: str | None = None,
    movement_subtype: str | None = None,
    attribute: str | None = None,
    normalized_value: str | None = None,
    entity: str | None = None,
    relation: str | None = None,
    value: str | None = None,
    polarity: str = "positive",
    certainty: str = "high",
    modality: str = "observed",
    negation_type: str = "none",
    axis: str = "general",
    normalized_text: str | None = None,
    original_text: str | None = None,
    subject: str = "suspect",
    event_tag: str = "general",
) -> dict:
    return {
        "relation_group": relation_group,
        "movement_subtype": movement_subtype,
        "attribute": attribute,
        "normalized_value": normalized_value,
        "entity": entity,
        "relation": relation,
        "value": value if value is not None else normalized_value,
        "polarity": polarity,
        "certainty": certainty,
        "modality": modality,
        "negation_type": negation_type,
        "axis": axis,
        "normalized_text": normalized_text if normalized_text is not None else (value if value is not None else normalized_value or ""),
        "original_text": original_text if original_text is not None else (value if value is not None else normalized_value or ""),
        "subject": subject,
        "event_tag": event_tag,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 1 — _refined_subtype
# ══════════════════════════════════════════════════════════════════════════════

class TestRefinedSubtype(unittest.TestCase):

    def test_movement_subtype_takes_priority_over_attribute(self):
        """movement_subtype is the most specific key — it wins over attribute."""
        c = _claim(movement_subtype="enter", attribute="movement_direction", relation_group="movement")
        self.assertEqual(_refined_subtype(c), "enter")

    def test_attribute_used_when_no_subtype(self):
        c = _claim(movement_subtype=None, attribute="payment_status", relation_group="payment")
        self.assertEqual(_refined_subtype(c), "payment_status")

    def test_relation_group_fallback_when_no_subtype_or_attribute(self):
        c = _claim(movement_subtype=None, attribute=None, relation_group="action")
        self.assertEqual(_refined_subtype(c), "action")

    def test_all_none_returns_none(self):
        c = _claim(movement_subtype=None, attribute=None, relation_group=None)
        self.assertIsNone(_refined_subtype(c))


# ══════════════════════════════════════════════════════════════════════════════
# 2 — _dimensions_compatible: same relation_group
# ══════════════════════════════════════════════════════════════════════════════

class TestDimensionsCompatibleSameGroup(unittest.TestCase):

    def test_same_group_no_subtypes_is_compatible(self):
        """Same relation_group, no movement subtypes → always comparable."""
        a = _claim(relation_group="payment")
        b = _claim(relation_group="payment")
        self.assertTrue(_dimensions_compatible(a, b))

    def test_same_group_same_subtype_is_compatible(self):
        a = _claim(relation_group="movement", movement_subtype="enter")
        b = _claim(relation_group="movement", movement_subtype="enter")
        self.assertTrue(_dimensions_compatible(a, b))

    def test_same_group_run_walk_is_compatible(self):
        """run/walk are declared comparable — movement pace comparison."""
        a = _claim(relation_group="movement", movement_subtype="run")
        b = _claim(relation_group="movement", movement_subtype="walk")
        self.assertTrue(_dimensions_compatible(a, b))

    def test_same_group_incompatible_subtypes_is_not_compatible(self):
        """enter and exit are different movement events — not directly comparable."""
        a = _claim(relation_group="movement", movement_subtype="enter")
        b = _claim(relation_group="movement", movement_subtype="exit")
        self.assertFalse(_dimensions_compatible(a, b))

    def test_same_group_enter_vs_run_is_not_compatible(self):
        """Entering a place vs running pace describe unrelated aspects."""
        a = _claim(relation_group="movement", movement_subtype="enter")
        b = _claim(relation_group="movement", movement_subtype="run")
        self.assertFalse(_dimensions_compatible(a, b))

    def test_same_group_direction_vs_exit_is_not_compatible(self):
        a = _claim(relation_group="movement", movement_subtype="direction")
        b = _claim(relation_group="movement", movement_subtype="exit")
        self.assertFalse(_dimensions_compatible(a, b))

    def test_same_entity_and_same_attribute_can_bridge_subtype_conflict(self):
        a = _claim(
            relation_group="movement",
            movement_subtype="direction",
            attribute="movement_direction",
            normalized_value="exit",
            entity="suspect",
        )
        b = _claim(
            relation_group="movement",
            movement_subtype="exit",
            attribute="movement_direction",
            normalized_value="exit",
            entity="suspect",
        )
        self.assertTrue(_dimensions_compatible(a, b))

    def test_same_entity_and_value_overlap_can_bridge_subtype_conflict(self):
        a = _claim(
            relation_group="movement",
            movement_subtype="direction",
            attribute="destination",
            normalized_value="toward_exit",
            entity="suspect",
        )
        b = _claim(
            relation_group="movement",
            movement_subtype="exit",
            attribute="movement_direction",
            normalized_value="exit",
            entity="suspect",
        )
        self.assertTrue(_dimensions_compatible(a, b))


# ══════════════════════════════════════════════════════════════════════════════
# 3 — _dimensions_compatible: different relation_groups
# ══════════════════════════════════════════════════════════════════════════════

class TestDimensionsCompatibleCrossGroup(unittest.TestCase):

    def test_object_and_theft_attempt_are_compatible(self):
        """concealment (object group) and theft_attempt belong to the same event."""
        a = _claim(relation_group="object")
        b = _claim(relation_group="theft_attempt")
        self.assertTrue(_dimensions_compatible(a, b))

    def test_clothing_and_appearance_are_not_compatible(self):
        """Clothing description vs appearance height describe unrelated properties."""
        a = _claim(relation_group="clothing")
        b = _claim(relation_group="appearance")
        self.assertFalse(_dimensions_compatible(a, b))

    def test_movement_and_payment_are_not_compatible(self):
        """Movement and payment describe entirely different aspects."""
        a = _claim(relation_group="movement")
        b = _claim(relation_group="payment")
        self.assertFalse(_dimensions_compatible(a, b))

    def test_cross_group_same_entity_and_aligned_attribute_can_be_compatible(self):
        a = _claim(
            relation_group="movement",
            attribute="movement_direction",
            normalized_value="exit",
            entity="suspect",
        )
        b = _claim(
            relation_group="action",
            attribute="movement_direction",
            normalized_value="exit",
            entity="suspect",
        )
        self.assertTrue(_dimensions_compatible(a, b))

    def test_cross_group_same_value_but_different_entity_stays_blocked(self):
        a = _claim(
            relation_group="movement",
            attribute="movement_direction",
            normalized_value="exit",
            entity="suspect",
        )
        b = _claim(
            relation_group="payment",
            attribute="destination",
            normalized_value="exit",
            entity="payment",
        )
        self.assertFalse(_dimensions_compatible(a, b))

    def test_missing_relation_group_passes_through(self):
        """No relation_group → cannot determine incompatibility → compatible."""
        a = _claim(relation_group=None, movement_subtype="enter")
        b = _claim(relation_group="movement", movement_subtype="enter")
        self.assertTrue(_dimensions_compatible(a, b))

    def test_both_missing_relation_group_passes_through(self):
        a = _claim(relation_group=None)
        b = _claim(relation_group=None)
        self.assertTrue(_dimensions_compatible(a, b))


class TestDimensionGuardIntegration(unittest.TestCase):

    def test_structurally_aligned_pair_is_not_forced_to_neutral(self):
        claim_a = _claim(
            relation_group="movement",
            movement_subtype="direction",
            attribute="movement_direction",
            normalized_value="exit",
            entity="suspect",
            relation="movement_state",
            event_tag="shared_event",
        )
        claim_b = _claim(
            relation_group="action",
            movement_subtype="exit",
            attribute="movement_direction",
            normalized_value="exit",
            entity="suspect",
            relation="movement_state",
            event_tag="shared_event",
        )
        pair = {
            "claim_a": claim_a,
            "claim_b": claim_b,
            "axis": "movement",
            "similarity": 0.9,
            "pair_weight": 1.0,
        }

        verdict, _, reasons, _ = _symbolic_compare(pair)
        self.assertNotEqual(verdict, "neutral")
        self.assertFalse(any("structurally incompatible dimensions" in reason for reason in reasons))

    def test_same_event_tag_but_different_dimensions_returns_neutral(self):
        claim_a = _claim(
            relation_group="movement",
            attribute="movement_direction",
            normalized_value="exit",
            relation="movement_state",
            event_tag="shared_event",
            axis="movement",
            entity="suspect",
        )
        claim_b = _claim(
            relation_group="payment",
            attribute="payment_status",
            normalized_value="unpaid",
            relation="payment_status",
            event_tag="shared_event",
            axis="payment",
            entity="payment",
        )
        pair = {
            "claim_a": claim_a,
            "claim_b": claim_b,
            "axis": "movement",
            "similarity": 0.9,
            "pair_weight": 1.0,
        }

        verdict, _, reasons, _ = _symbolic_compare(pair)
        self.assertEqual(verdict, "neutral")
        self.assertTrue(any("not dimensionally comparable" in reason for reason in reasons))

    def test_uncertainty_claim_does_not_create_direct_contradiction(self):
        claim_a = _claim(
            relation_group="movement",
            attribute="movement_direction",
            movement_subtype="enter",
            normalized_value="entered_back_door",
            relation="movement_state",
            polarity="positive",
            entity="suspect",
            axis="movement",
            event_tag="movement",
        )
        claim_b = _claim(
            relation_group="movement",
            attribute="movement_direction",
            movement_subtype="enter",
            normalized_value="entered_back_door",
            relation="movement_state",
            polarity="negative",
            entity="suspect",
            axis="movement",
            event_tag="movement",
            negation_type="observation_negation",
            certainty="low",
            modality="inferred",
        )
        pair = {
            "claim_a": claim_a,
            "claim_b": claim_b,
            "axis": "movement",
            "similarity": 0.95,
            "pair_weight": 1.0,
        }

        verdict, _, _, _ = _symbolic_compare(pair)
        self.assertEqual(verdict, "possible_contradiction")

    def test_uncertain_attribute_conflict_is_downgraded_from_contradiction(self):
        claim_a = _claim(
            relation_group="payment",
            attribute="payment_status",
            normalized_value="paid",
            relation="payment_status",
            polarity="positive",
            entity="payment",
            axis="payment",
            event_tag="payment",
        )
        claim_b = _claim(
            relation_group="payment",
            attribute="payment_status",
            normalized_value="paid",
            relation="payment_status",
            polarity="negative",
            entity="payment",
            axis="payment",
            event_tag="payment",
            certainty="low",
            modality="inferred",
        )
        pair = {
            "claim_a": claim_a,
            "claim_b": claim_b,
            "axis": "payment",
            "similarity": 0.95,
            "pair_weight": 1.0,
        }

        verdict, _, _, _ = _symbolic_compare(pair)
        self.assertEqual(verdict, "possible_contradiction")

    def test_final_contradiction_requires_same_semantic_attribute(self):
        claim_a = _claim(
            relation_group="movement",
            attribute="movement_direction",
            normalized_value="exit",
            relation="movement_state",
            polarity="positive",
            entity="suspect",
            axis="movement",
            event_tag="shared_event",
        )
        claim_b = _claim(
            relation_group="movement",
            attribute="movement_pace",
            normalized_value="fast",
            relation="speed",
            polarity="negative",
            entity="suspect",
            axis="movement",
            event_tag="shared_event",
        )
        pair = {
            "witness_a": "w1",
            "witness_b": "w2",
            "claim_a": claim_a,
            "claim_b": claim_b,
            "axis": "movement",
            "similarity": 0.95,
            "pair_weight": 1.0,
            "nli_allowed": False,
        }

        result, debug_pair = _classify_pair(pair)
        self.assertIsNone(result)
        self.assertEqual(debug_pair["verdict"], "neutral")
        self.assertTrue(
            any("same semantic attribute" in reason for reason in debug_pair["reasons"])
            or debug_pair.get("comparability") in {"insufficient_comparability", "partial"}
        )

    def test_final_agreement_requires_non_weak_claims(self):
        claim_a = _claim(
            relation_group="payment",
            attribute="payment_status",
            normalized_value="paid",
            relation="payment_status",
            polarity="positive",
            entity="payment",
            axis="payment",
            event_tag="payment",
        )
        claim_b = _claim(
            relation_group="payment",
            attribute="payment_status",
            normalized_value="paid",
            relation="payment_status",
            polarity="positive",
            entity="payment",
            axis="payment",
            event_tag="payment",
            certainty="low",
            modality="inferred",
        )
        pair = {
            "witness_a": "w1",
            "witness_b": "w2",
            "claim_a": claim_a,
            "claim_b": claim_b,
            "axis": "payment",
            "similarity": 0.95,
            "pair_weight": 1.0,
            "nli_allowed": False,
        }

        result, debug_pair = _classify_pair(pair)
        self.assertIsNone(result)
        self.assertEqual(debug_pair["verdict"], "neutral")
        self.assertTrue(any("Uncertain/observational claim versus factual assertion" in reason for reason in debug_pair["reasons"]))

    def test_strong_anchored_contradiction_survives_final_guard(self):
        claim_a = _claim(
            relation_group="payment",
            attribute="payment_status",
            normalized_value="paid",
            relation="payment_status",
            polarity="positive",
            entity="payment",
            axis="payment",
            event_tag="payment",
        )
        claim_b = _claim(
            relation_group="payment",
            attribute="payment_status",
            normalized_value="paid",
            relation="payment_status",
            polarity="negative",
            entity="payment",
            axis="payment",
            event_tag="payment",
            negation_type="factual_negation",
        )
        pair = {
            "witness_a": "w1",
            "witness_b": "w2",
            "claim_a": claim_a,
            "claim_b": claim_b,
            "axis": "payment",
            "similarity": 0.95,
            "pair_weight": 1.0,
            "nli_allowed": False,
        }

        result, debug_pair = _classify_pair(pair)
        self.assertIsNotNone(result)
        self.assertEqual(result["final"]["verdict"], "contradiction")
        self.assertEqual(debug_pair["verdict"], "contradiction")


class TestClaimAlignmentDimensions(unittest.TestCase):

    def test_same_event_tag_without_attribute_or_value_alignment_is_not_paired(self):
        left = [_claim(
            event_tag="theft",
            axis="movement",
            relation="movement_state",
            relation_group="movement",
            attribute="movement_direction",
            normalized_value="exit",
            normalized_text="exit toward door",
        )]
        right = [_claim(
            event_tag="theft",
            axis="payment",
            relation="payment_status",
            relation_group="payment",
            attribute="payment_status",
            normalized_value="unpaid",
            normalized_text="without payment",
            entity="payment",
        )]

        self.assertEqual(align_claims(left, right), [])

    def test_same_event_tag_with_shared_attribute_alignment_is_paired(self):
        left = [_claim(
            event_tag="movement",
            axis="movement",
            relation="movement_state",
            relation_group="movement",
            attribute="movement_direction",
            normalized_value="exit",
            normalized_text="exit",
        )]
        right = [_claim(
            event_tag="movement",
            axis="movement",
            relation="movement_target",
            relation_group="movement",
            attribute="movement_direction",
            normalized_value="exit",
            normalized_text="exit from store",
        )]

        pairs = align_claims(left, right)
        self.assertEqual(len(pairs), 1)


class TestEvidenceConfidenceGate(unittest.TestCase):

    def test_confident_contradiction_requires_factual_hard_conflict(self):
        pair = {
            "claim_a": _claim(attribute="payment_status", normalized_value="paid", entity="payment", relation="payment_status", relation_group="payment", axis="payment", event_tag="payment"),
            "claim_b": _claim(attribute="payment_status", normalized_value="unpaid", entity="payment", relation="payment_status", relation_group="payment", axis="payment", event_tag="payment", polarity="negative"),
        }
        self.assertTrue(_is_confident_contradiction(pair))
        self.assertFalse(_is_meaningful_possible(pair))

    def test_observation_limited_conflict_is_only_possible(self):
        pair = {
            "claim_a": _claim(attribute="object_presence", normalized_value="with_item", entity="item", relation="object_presence", relation_group="object", axis="object", event_tag="weapon"),
            "claim_b": _claim(attribute="object_presence", normalized_value="with_item", entity="item", relation="object_presence", relation_group="object", axis="object", event_tag="weapon", polarity="negative", negation_type="observation_negation"),
        }
        self.assertFalse(_is_confident_contradiction(pair))
        self.assertTrue(_is_meaningful_possible(pair))

    def test_confident_agreement_requires_factual_value_alignment(self):
        pair = {
            "claim_a": _claim(attribute="payment_status", normalized_value="paid", entity="payment", relation="payment_status", relation_group="payment", axis="payment", event_tag="payment"),
            "claim_b": _claim(attribute="payment_status", normalized_value="paid", entity="payment", relation="payment_status", relation_group="payment", axis="payment", event_tag="payment"),
        }
        self.assertTrue(_is_confident_agreement(pair))

    def test_uncertain_agreement_is_hidden(self):
        pair = {
            "witness_a": "w1",
            "witness_b": "w2",
            "axis": "payment",
            "similarity": 0.95,
            "pair_weight": 1.0,
            "nli_allowed": False,
            "claim_a": _claim(attribute="payment_status", normalized_value="paid", entity="payment", relation="payment_status", relation_group="payment", axis="payment", event_tag="payment"),
            "claim_b": _claim(attribute="payment_status", normalized_value="paid", entity="payment", relation="payment_status", relation_group="payment", axis="payment", event_tag="payment", certainty="low", modality="inferred"),
        }
        self.assertFalse(_is_confident_agreement(pair))
        result, debug_pair = _classify_pair(pair)
        self.assertIsNone(result)
        self.assertEqual(debug_pair["verdict"], "neutral")

    def test_movement_pace_conflict_can_only_be_possible(self):
        pair = {
            "claim_a": _claim(attribute="movement_pace", normalized_value="fast", entity="suspect", relation="speed", relation_group="movement", axis="movement", event_tag="movement"),
            "claim_b": _claim(attribute="movement_pace", normalized_value="slow", entity="suspect", relation="speed", relation_group="movement", axis="movement", event_tag="movement"),
        }
        self.assertFalse(_is_confident_contradiction(pair))
        self.assertTrue(_is_meaningful_possible(pair))

    def test_temporal_vs_event_action_is_neutral(self):
        pair = {
            "claim_a": _claim(attribute="temporal", normalized_value="arrived_after_event", entity="event", relation="time", relation_group="time", axis="time", event_tag="time", subject="witness"),
            "claim_b": _claim(attribute="payment_status", normalized_value="paid", entity="payment", relation="payment_status", relation_group="payment", axis="payment", event_tag="payment"),
        }
        self.assertFalse(_is_confident_contradiction(pair))
        self.assertFalse(_is_confident_agreement(pair))
        self.assertFalse(_is_meaningful_possible(pair))


if __name__ == "__main__":
    unittest.main()
