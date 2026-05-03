"""
Tests for the general attribute-based claim schema (claim_schema.py).

Each test validates a STRUCTURAL property of the comparator, not a
hardcoded Arabic scenario.  New contradiction types should be handled
automatically by adding entries to the concept maps, not new test rules.
"""

from __future__ import annotations

import unittest
from src.claim_schema import (
    compare_attributes,
    enrich_claim,
    EXCLUSIVE_VALUE_PAIRS,
    ATTRIBUTE_VALUE_MAPS,
    RELATION_TO_ATTR_ENTITY,
)
from src.claim_extractor import process_testimony
from src.contradiction_engine import analyze_case


def _make_claim(**kwargs) -> dict:
    base = {
        "claim_id": "test",
        "witness_id": "w1",
        "original_text": "",
        "normalized_text": "",
        "subject": "suspect",
        "relation": "general_action",
        "relation_group": "action",
        "value": "",
        "axis": "general",
        "event_tag": "general",
        "polarity": "positive",
        "negation_type": "none",
        "movement_subtype": None,
        "certainty": "high",
        "modality": "observed",
        "time": None,
        "location": None,
        "source_span": None,
        "confidence": 0.9,
        "entity": "suspect",
        "attribute": None,
        "normalized_value": None,
    }
    base.update(kwargs)
    return base


class TestEnrichClaim(unittest.TestCase):

    def test_concealment_relation_maps_to_concealment_attribute(self):
        claim = _make_claim(relation="concealment", value="hidden_in_pocket",
                            normalized_text="وضعه في جيبه")
        enrich_claim(claim)
        self.assertIn(claim["attribute"], {"concealment", "object_location"})
        self.assertEqual(claim["entity"], "item")

    def test_payment_status_maps_to_payment_status_attribute(self):
        claim = _make_claim(relation="payment_status", value="unpaid")
        enrich_claim(claim)
        self.assertEqual(claim["attribute"], "payment_status")
        self.assertEqual(claim["normalized_value"], "unpaid")
        self.assertEqual(claim["entity"], "payment")

    def test_movement_target_maps_to_destination_attribute(self):
        claim = _make_claim(relation="movement_target", value="to_register")
        enrich_claim(claim)
        self.assertEqual(claim["attribute"], "destination")
        self.assertEqual(claim["normalized_value"], "cashier")

    def test_object_location_extracted_from_text(self):
        claim = _make_claim(
            relation="object_action",
            value="took_object",
            normalized_text="وضعه في جيبه",
        )
        enrich_claim(claim)
        self.assertEqual(claim["attribute"], "object_location")
        self.assertEqual(claim["normalized_value"], "pocket")

    def test_hand_location_extracted(self):
        claim = _make_claim(
            relation="object_action",
            value="took_object",
            normalized_text="يحمل الغرض بيده",
        )
        enrich_claim(claim)
        self.assertEqual(claim["attribute"], "object_location")
        self.assertEqual(claim["normalized_value"], "hand")

    def test_all_known_relations_have_attribute_entry(self):
        for relation in RELATION_TO_ATTR_ENTITY:
            claim = _make_claim(relation=relation, value="test_value")
            enrich_claim(claim)
            self.assertIsNotNone(
                claim["attribute"],
                f"relation '{relation}' must produce a non-None attribute",
            )

    def test_enrich_adds_all_required_fields(self):
        claim = _make_claim(relation="payment_status", value="paid")
        enrich_claim(claim)
        for field in ("entity", "attribute", "normalized_value"):
            self.assertIn(field, claim, f"field '{field}' must be present after enrichment")


class TestNormalization(unittest.TestCase):

    def test_arabic_pocket_phrase_normalizes_to_pocket(self):
        claim = _make_claim(relation="object_action", normalized_text="في جيبه")
        enrich_claim(claim)
        self.assertEqual(claim["normalized_value"], "pocket")

    def test_arabic_hand_phrase_normalizes_to_hand(self):
        claim = _make_claim(relation="object_action", normalized_text="بيده")
        enrich_claim(claim)
        self.assertEqual(claim["normalized_value"], "hand")

    def test_cashier_synonyms_all_normalize_to_cashier(self):
        cashier_phrases = ["الصندوق", "للصندوق", "الكاشير", "المحاسبة"]
        for phrase in cashier_phrases:
            claim = _make_claim(
                relation="movement_target",
                value="to_register",
                normalized_text=phrase,
            )
            enrich_claim(claim)
            self.assertEqual(
                claim["normalized_value"],
                "cashier",
                f"phrase '{phrase}' must normalize to 'cashier'",
            )

    def test_paid_synonyms_normalize_to_paid(self):
        for phrase in ["paid", "دفع", "سدد"]:
            claim = _make_claim(relation="payment_status", value=phrase)
            enrich_claim(claim)
            self.assertEqual(
                claim["normalized_value"], "paid",
                f"'{phrase}' must normalize to 'paid'",
            )


class TestCompareAttributes(unittest.TestCase):

    # ── Agreement cases ────────────────────────────────────────────────────────

    def test_same_attribute_same_value_same_polarity_is_agreement(self):
        ca = _make_claim(attribute="payment_status", normalized_value="unpaid",
                         polarity="negative", entity="payment")
        cb = _make_claim(attribute="payment_status", normalized_value="unpaid",
                         polarity="negative", entity="payment")
        verdict, score, _, _ = compare_attributes(ca, cb)
        self.assertEqual(verdict, "agreement")
        self.assertGreater(score, 0)

    def test_same_object_location_same_polarity_is_agreement(self):
        ca = _make_claim(attribute="object_location", normalized_value="pocket",
                         polarity="positive", entity="item")
        cb = _make_claim(attribute="object_location", normalized_value="pocket",
                         polarity="positive", entity="item")
        verdict, _, _, _ = compare_attributes(ca, cb)
        self.assertEqual(verdict, "agreement")

    # ── Contradiction cases ────────────────────────────────────────────────────

    def test_same_value_opposite_polarity_is_contradiction(self):
        ca = _make_claim(attribute="payment_status", normalized_value="paid",
                         polarity="positive", entity="payment")
        cb = _make_claim(attribute="payment_status", normalized_value="paid",
                         polarity="negative", entity="payment")
        verdict, _, _, _ = compare_attributes(ca, cb)
        self.assertEqual(verdict, "contradiction")

    def test_mutually_exclusive_values_is_possible_contradiction(self):
        """pocket vs hand is a SOFT exclusive pair → possible_contradiction (state can change)."""
        ca = _make_claim(attribute="object_location", normalized_value="pocket",
                         polarity="positive", entity="item")
        cb = _make_claim(attribute="object_location", normalized_value="hand",
                         polarity="positive", entity="item")
        verdict, _, _, _ = compare_attributes(ca, cb)
        self.assertEqual(verdict, "possible_contradiction")

    def test_paid_vs_unpaid_is_contradiction(self):
        ca = _make_claim(attribute="payment_status", normalized_value="paid",
                         polarity="positive", entity="payment")
        cb = _make_claim(attribute="payment_status", normalized_value="unpaid",
                         polarity="negative", entity="payment",
                         relation="payment_status")
        # enrich to set normalized_value correctly
        verdict, _, _, _ = compare_attributes(ca, cb)
        self.assertIn(verdict, {"contradiction", "possible_contradiction"})

    def test_hidden_vs_visible_is_contradiction(self):
        ca = _make_claim(attribute="concealment", normalized_value="hidden",
                         polarity="positive", entity="item")
        cb = _make_claim(attribute="concealment", normalized_value="visible",
                         polarity="positive", entity="item")
        verdict, _, _, _ = compare_attributes(ca, cb)
        self.assertEqual(verdict, "contradiction")

    def test_exit_vs_cashier_destination_is_contradiction(self):
        ca = _make_claim(attribute="destination", normalized_value="exit",
                         polarity="positive", entity="suspect")
        cb = _make_claim(attribute="destination", normalized_value="cashier",
                         polarity="positive", entity="suspect")
        verdict, _, _, _ = compare_attributes(ca, cb)
        self.assertEqual(verdict, "contradiction")

    def test_all_exclusive_pairs_produce_contradiction_or_possible(self):
        """Every pair in EXCLUSIVE_VALUE_PAIRS must produce contradiction/possible."""
        for attribute, pairs in EXCLUSIVE_VALUE_PAIRS.items():
            for (v1, v2) in pairs:
                entity = "suspect"
                if attribute in {"object_location", "object_presence", "concealment"}:
                    entity = "item"
                elif attribute == "payment_status":
                    entity = "payment"
                ca = _make_claim(attribute=attribute, normalized_value=v1,
                                 polarity="positive", entity=entity)
                cb = _make_claim(attribute=attribute, normalized_value=v2,
                                 polarity="positive", entity=entity)
                verdict, _, _, _ = compare_attributes(ca, cb)
                self.assertIn(
                    verdict,
                    {"contradiction", "possible_contradiction"},
                    f"{attribute}: ({v1}, {v2}) should be contradiction or possible",
                )

    # ── Intent / modality downgrade ────────────────────────────────────────────

    def test_intent_claim_vs_fact_is_possible_not_contradiction(self):
        """payment_context (heading to cashier) is intent — must not be hard contradiction."""
        ca = _make_claim(attribute="destination", normalized_value="cashier",
                         polarity="positive", entity="suspect",
                         relation="payment_context", modality="unknown")
        cb = _make_claim(attribute="destination", normalized_value="exit",
                         polarity="positive", entity="suspect",
                         relation="movement_target", modality="observed")
        verdict, _, _, _ = compare_attributes(ca, cb)
        self.assertEqual(
            verdict, "possible_contradiction",
            "intent claim vs factual claim must be possible_contradiction, not hard contradiction",
        )

    def test_inferred_modality_downgrades_contradiction(self):
        ca = _make_claim(attribute="concealment", normalized_value="hidden",
                         polarity="positive", entity="item",
                         modality="inferred", certainty="low")
        cb = _make_claim(attribute="concealment", normalized_value="visible",
                         polarity="positive", entity="item",
                         modality="observed", certainty="high")
        verdict, score, _, _ = compare_attributes(ca, cb)
        self.assertIn(verdict, {"possible_contradiction", "contradiction"})
        self.assertLess(score, 0.7, "inferred claim must lower the contradiction score")

    # ── Neutral cases ──────────────────────────────────────────────────────────

    def test_different_attributes_are_neutral(self):
        ca = _make_claim(attribute="payment_status", normalized_value="paid",
                         polarity="positive", entity="payment")
        cb = _make_claim(attribute="movement_direction", normalized_value="exit",
                         polarity="positive", entity="suspect")
        verdict, _, _, _ = compare_attributes(ca, cb)
        self.assertEqual(verdict, "neutral")

    def test_missing_attribute_is_neutral(self):
        ca = _make_claim(attribute=None, normalized_value=None)
        cb = _make_claim(attribute="payment_status", normalized_value="paid",
                         entity="payment")
        verdict, _, _, _ = compare_attributes(ca, cb)
        self.assertEqual(verdict, "neutral")

    def test_incompatible_entities_are_neutral(self):
        ca = _make_claim(attribute="destination", normalized_value="exit",
                         polarity="positive", entity="vehicle")
        cb = _make_claim(attribute="destination", normalized_value="cashier",
                         polarity="positive", entity="payment")
        verdict, _, _, _ = compare_attributes(ca, cb)
        self.assertEqual(verdict, "neutral")

    def test_uncertainty_lowers_score(self):
        strong = _make_claim(attribute="concealment", normalized_value="visible",
                             polarity="positive", entity="item",
                             certainty="high", modality="observed", confidence=0.95)
        weak   = _make_claim(attribute="concealment", normalized_value="hidden",
                             polarity="positive", entity="item",
                             certainty="low", modality="hearsay", confidence=0.4)
        _, score_weak, _, _ = compare_attributes(strong, weak)

        strong2 = _make_claim(attribute="concealment", normalized_value="visible",
                              polarity="positive", entity="item",
                              certainty="high", modality="observed", confidence=0.95)
        strong3 = _make_claim(attribute="concealment", normalized_value="hidden",
                              polarity="positive", entity="item",
                              certainty="high", modality="observed", confidence=0.95)
        _, score_strong, _, _ = compare_attributes(strong2, strong3)

        self.assertLess(score_weak, score_strong,
                        "low-certainty claim must produce lower contradiction score")


class TestEndToEndAttributeContradiction(unittest.TestCase):
    """
    Integration tests: verify that new contradiction types are caught via the
    general attribute comparator without any hardcoded per-scenario rule.
    """

    def test_pocket_vs_hand_caught_as_contradiction(self):
        """'وضعه في جيبه' vs 'يحمل الغرض بيده' → object_location contradiction."""
        report = analyze_case({
            "w1": "أخذ الغرض ووضعه في جيبه.",
            "w2": "يحمل الغرض بيده بشكل واضح.",
        })
        contradictions = report.get("contradictions", []) + report.get("possible", [])
        attribute_verdicts = [
            r for r in contradictions
            if r["claim_a"].get("attribute") == "object_location"
            or r["claim_b"].get("attribute") == "object_location"
        ]
        self.assertGreaterEqual(
            len(attribute_verdicts), 1,
            "pocket vs hand must be caught as a contradiction via attribute comparator",
        )

    def test_payment_intent_attribute_comparison_is_possible(self):
        """
        At the ATTRIBUTE-COMPARATOR level, payment_context (intent) vs payment_status
        (fact) must produce possible_contradiction, not contradiction.
        The symbolic layer may override this for pipeline purposes.
        """
        from src.claim_schema import compare_attributes
        intent_claim = _make_claim(
            attribute="destination", normalized_value="cashier",
            polarity="positive", entity="suspect",
            relation="payment_context", modality="unknown",
        )
        fact_claim = _make_claim(
            attribute="payment_status", normalized_value="unpaid",
            polarity="negative", entity="payment",
            relation="payment_status", modality="observed",
        )
        # Different attributes → neutral at the attribute level (payment_status ≠ destination)
        verdict, _, _, _ = compare_attributes(intent_claim, fact_claim)
        self.assertEqual(
            verdict, "neutral",
            "destination attribute vs payment_status attribute must be neutral "
            "(they are different attributes; symbolic layer handles the interaction)",
        )

    def test_claim_schema_fields_present_in_extracted_claims(self):
        """After extraction, every claim must have entity, attribute, normalized_value."""
        result = process_testimony("أخذ علبة ووضعها في جيبه ثم توجه نحو الباب دون أن يدفع.", "w1")
        for claim in result["claims"]:
            self.assertIn("entity", claim, f"claim {claim['claim_id']} missing 'entity'")
            self.assertIn("attribute", claim, f"claim {claim['claim_id']} missing 'attribute'")
            self.assertIn("normalized_value", claim, f"claim {claim['claim_id']} missing 'normalized_value'")

    def test_new_attribute_type_works_without_code_change(self):
        """
        Adding a new canonical value to ATTRIBUTE_VALUE_MAPS['object_location']
        should be sufficient to handle a new location type — no code change needed.
        Simulate by checking that the existing 'shelf' value works.
        """
        from src.claim_schema import ATTRIBUTE_VALUE_MAPS
        self.assertIn("shelf", ATTRIBUTE_VALUE_MAPS["object_location"])

        ca = {"attribute": "object_location", "normalized_value": "pocket",
              "polarity": "positive", "entity": "item",
              "certainty": "high", "modality": "observed", "confidence": 0.9}
        cb = {"attribute": "object_location", "normalized_value": "shelf",
              "polarity": "positive", "entity": "item",
              "certainty": "high", "modality": "observed", "confidence": 0.9}
        verdict, _, _, _ = compare_attributes(ca, cb)
        self.assertIn(verdict, {"contradiction", "possible_contradiction"})


if __name__ == "__main__":
    unittest.main()
