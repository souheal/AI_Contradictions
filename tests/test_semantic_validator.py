"""
Tests for the Semantic Validator Layer (SVL).

All tests use structural claim fields only — no hardcoded Arabic text or
scenario-specific logic.  Model-dependent tests mock predict_nli so the
suite runs without requiring a loaded NLI model.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from src.contradiction_engine import (
    SV_LOW_CONFIDENCE_THRESHOLD,
    SV_NLI_STRONG_THRESHOLD,
    _classify_claim_type,
    _classify_pair,
    _sv_are_comparable,
    _sv_model_call,
    _sv_needs_model,
    semantic_validator,
)


# ── Minimal claim factory ─────────────────────────────────────────────────────

def _claim(
    *,
    certainty: str = "high",
    modality: str = "observed",
    negation_type: str = "none",
    axis: str = "general",
    attribute: str | None = None,
    normalized_value: str | None = None,
    entity: str | None = "suspect",
    relation: str | None = None,
    relation_group: str | None = None,
    polarity: str = "positive",
    value: str | None = None,
    event_tag: str = "general",
    confidence: float = 0.6,
    original_text: str = "claim text example",
    normalized_text: str = "",
) -> dict:
    return {
        "certainty": certainty,
        "modality": modality,
        "negation_type": negation_type,
        "axis": axis,
        "attribute": attribute,
        "normalized_value": normalized_value,
        "entity": entity,
        "relation": relation,
        "relation_group": relation_group,
        "polarity": polarity,
        "value": value or normalized_value or "",
        "event_tag": event_tag,
        "confidence": confidence,
        "original_text": original_text,
        "normalized_text": normalized_text,
        "movement_subtype": None,
    }


def _pair(ca: dict, cb: dict, *, similarity: float = 0.5, pair_weight: float = 0.8) -> dict:
    return {
        "witness_a": "w1",
        "witness_b": "w2",
        "claim_a": ca,
        "claim_b": cb,
        "axis": ca.get("axis", "general"),
        "similarity": similarity,
        "pair_weight": pair_weight,
        "nli_allowed": False,
        "relation_match": False,
        "relation_compatible": False,
        "event_tag_match": False,
        "event_tag_compatible": False,
    }


def _strong_fact_claim(**kwargs) -> dict:
    defaults = dict(certainty="high", modality="observed", negation_type="none")
    defaults.update(kwargs)
    return _claim(**defaults)


# ══════════════════════════════════════════════════════════════════════════════
# 1 — _classify_claim_type
# ══════════════════════════════════════════════════════════════════════════════

class TestClassifyClaimType(unittest.TestCase):

    def test_high_certainty_observed_is_fact(self):
        c = _claim(certainty="high", modality="observed", negation_type="none")
        self.assertEqual(_classify_claim_type(c), "core_fact")

    def test_medium_certainty_unknown_is_fact(self):
        c = _claim(certainty="medium", modality="unknown", negation_type="none")
        self.assertEqual(_classify_claim_type(c), "core_fact")

    def test_low_certainty_is_uncertainty(self):
        c = _claim(certainty="low", modality="observed")
        self.assertEqual(_classify_claim_type(c), "inference/opinion")

    def test_opinion_modality_is_uncertainty(self):
        c = _claim(certainty="high", modality="opinion")
        self.assertEqual(_classify_claim_type(c), "inference/opinion")

    def test_hearsay_modality_is_uncertainty(self):
        c = _claim(modality="hearsay")
        self.assertEqual(_classify_claim_type(c), "inference/opinion")

    def test_inferred_modality_is_uncertainty(self):
        c = _claim(modality="inferred")
        self.assertEqual(_classify_claim_type(c), "inference/opinion")

    def test_observation_negation_is_observation(self):
        c = _claim(negation_type="observation_negation", certainty="high")
        self.assertEqual(_classify_claim_type(c), "observation_gap")

    def test_temporal_axis_is_temporal(self):
        c = _claim(axis="time")
        self.assertEqual(_classify_claim_type(c), "sequence")

    def test_temporal_attribute_is_temporal(self):
        c = _claim(attribute="temporal")
        self.assertEqual(_classify_claim_type(c), "sequence")

    def test_temporal_takes_priority_over_uncertainty(self):
        c = _claim(axis="time", certainty="low", modality="hearsay")
        self.assertEqual(_classify_claim_type(c), "inference/opinion")

    def test_observation_takes_priority_over_uncertainty(self):
        c = _claim(negation_type="observation_negation", certainty="low", modality="inferred")
        self.assertEqual(_classify_claim_type(c), "observation_gap")

    def test_returns_one_of_five_valid_types(self):
        valid = {"core_fact", "inference/opinion", "observation_gap", "sequence", "description"}
        cases = [
            _claim(),
            _claim(certainty="low"),
            _claim(modality="hearsay"),
            _claim(negation_type="observation_negation"),
            _claim(axis="time"),
            _claim(attribute="temporal"),
            _claim(attribute="location"),
        ]
        for c in cases:
            self.assertIn(_classify_claim_type(c), valid)


# ══════════════════════════════════════════════════════════════════════════════
# 2 — _sv_are_comparable
# ══════════════════════════════════════════════════════════════════════════════

class TestSvAreComparable(unittest.TestCase):

    def _p(self, ca, cb):
        return {"claim_a": ca, "claim_b": cb}

    def test_both_fact_is_comparable(self):
        ca = _claim()
        cb = _claim()
        ok, _ = _sv_are_comparable(ca, cb, self._p(ca, cb))
        self.assertTrue(ok)

    def test_both_uncertainty_is_not_comparable(self):
        ca = _claim(certainty="low")
        cb = _claim(modality="hearsay")
        ok, reason = _sv_are_comparable(ca, cb, self._p(ca, cb))
        self.assertEqual(ok, "insufficient_comparability")
        self.assertIn("strong enough", reason.lower())

    def test_both_observation_is_not_comparable(self):
        ca = _claim(negation_type="observation_negation")
        cb = _claim(negation_type="observation_negation")
        ok, _ = _sv_are_comparable(ca, cb, self._p(ca, cb))
        self.assertEqual(ok, "insufficient_comparability")

    def test_observation_plus_uncertainty_is_not_comparable(self):
        ca = _claim(negation_type="observation_negation")
        cb = _claim(certainty="low")
        ok, _ = _sv_are_comparable(ca, cb, self._p(ca, cb))
        self.assertEqual(ok, "insufficient_comparability")

    def test_temporal_mismatch_is_not_comparable(self):
        ca = _claim(axis="time")
        cb = _claim(axis="general")
        ok, reason = _sv_are_comparable(ca, cb, self._p(ca, cb))
        self.assertEqual(ok, "insufficient_comparability")
        self.assertIn("temporal", reason.lower())

    def test_both_temporal_is_comparable(self):
        ca = _claim(axis="time")
        cb = _claim(axis="time")
        ok, _ = _sv_are_comparable(ca, cb, self._p(ca, cb))
        self.assertIn(ok, {"full", "partial"})

    def test_fact_vs_uncertainty_with_anchor_is_comparable(self):
        ca = _claim(attribute="payment_status", normalized_value="paid")
        cb = _claim(certainty="low", attribute="payment_status", normalized_value="paid")
        ok, _ = _sv_are_comparable(ca, cb, self._p(ca, cb))
        self.assertIn(ok, {"full", "partial"})

    def test_fact_vs_observation_without_anchor_is_not_comparable(self):
        ca = _claim(attribute="payment_status", normalized_value="paid")
        cb = _claim(negation_type="observation_negation", attribute=None, normalized_value=None)
        ok, reason = _sv_are_comparable(ca, cb, self._p(ca, cb))
        self.assertEqual(ok, "insufficient_comparability")
        self.assertIn("anchor", reason.lower())

    def test_fact_vs_observation_with_anchor_is_comparable(self):
        ca = _claim(attribute="payment_status", normalized_value="paid")
        cb = _claim(negation_type="observation_negation", attribute="payment_status", normalized_value="paid")
        ok, _ = _sv_are_comparable(ca, cb, self._p(ca, cb))
        self.assertEqual(ok, "unknown_observation")


# ══════════════════════════════════════════════════════════════════════════════
# 3 — semantic_validator flags
# ══════════════════════════════════════════════════════════════════════════════

class TestSemanticValidatorFlags(unittest.TestCase):

    def test_both_fact_strong_claims_suggestion_is_none(self):
        ca = _strong_fact_claim()
        cb = _strong_fact_claim()
        p = _pair(ca, cb)
        semantic_validator(p)
        self.assertIsNone(p["sv_suggestion"])
        self.assertEqual(p["sv_claim_type_a"], "core_fact")
        self.assertEqual(p["sv_claim_type_b"], "core_fact")
        self.assertEqual(p["sv_confidence"], "high")

    def test_both_uncertainty_suggestion_is_skip(self):
        ca = _claim(certainty="low")
        cb = _claim(modality="hearsay")
        p = _pair(ca, cb)
        semantic_validator(p)
        self.assertEqual(p["sv_suggestion"], "skip")
        self.assertFalse(p["sv_comparable"])

    def test_observation_vs_fact_with_anchor_suggestion_is_downgrade(self):
        ca = _claim(attribute="payment_status", normalized_value="paid")
        cb = _claim(negation_type="observation_negation", attribute="payment_status", normalized_value="paid")
        p = _pair(ca, cb)
        semantic_validator(p)
        self.assertEqual(p["sv_suggestion"], "downgrade")
        self.assertTrue(p["sv_comparable"])
        self.assertEqual(p["sv_comparability"], "unknown_observation")

    def test_uncertainty_vs_fact_with_anchor_suggestion_is_downgrade(self):
        ca = _claim(attribute="payment_status", normalized_value="paid")
        cb = _claim(certainty="low", modality="inferred", attribute="payment_status", normalized_value="unpaid")
        p = _pair(ca, cb)
        semantic_validator(p)
        self.assertEqual(p["sv_suggestion"], "downgrade")

    def test_temporal_mismatch_suggestion_is_skip(self):
        ca = _claim(axis="time")
        cb = _claim(axis="general")
        p = _pair(ca, cb)
        semantic_validator(p)
        self.assertEqual(p["sv_suggestion"], "skip")

    def test_sv_flags_always_written(self):
        ca = _claim()
        cb = _claim()
        p = _pair(ca, cb)
        semantic_validator(p)
        for key in ("sv_claim_type_a", "sv_claim_type_b", "sv_comparability", "sv_comparable",
                    "sv_comp_reason", "sv_confidence", "sv_suggestion", "sv_model_reason"):
            self.assertIn(key, p)


# ══════════════════════════════════════════════════════════════════════════════
# 4 — _sv_needs_model gate
# ══════════════════════════════════════════════════════════════════════════════

class TestSvNeedsModel(unittest.TestCase):

    @staticmethod
    def _weak_claim(**kwargs):
        defaults = dict(certainty="low", modality="opinion", confidence=0.2)
        defaults.update(kwargs)
        return _claim(**defaults)

    def test_strong_claims_do_not_trigger_model(self):
        ca = _strong_fact_claim()
        cb = _strong_fact_claim()
        p = _pair(ca, cb)
        self.assertFalse(_sv_needs_model(p, {"sv_comparable": True}))

    def test_one_strong_one_weak_does_not_trigger_model(self):
        ca = _strong_fact_claim()
        cb = self._weak_claim()
        p = _pair(ca, cb)
        self.assertFalse(_sv_needs_model(p, {"sv_comparable": True}))

    def test_not_comparable_does_not_trigger_model(self):
        ca = self._weak_claim()
        cb = self._weak_claim()
        p = _pair(ca, cb)
        self.assertFalse(_sv_needs_model(p, {"sv_comparable": False}))

    def test_strong_anchor_does_not_trigger_model(self):
        ca = self._weak_claim(attribute="payment_status", normalized_value="paid")
        cb = self._weak_claim(attribute="payment_status", normalized_value="paid")
        p = _pair(ca, cb)
        self.assertFalse(_sv_needs_model(p, {"sv_comparable": True}))

    def test_hard_exclusive_pair_does_not_trigger_model(self):
        ca = self._weak_claim(attribute="payment_status", normalized_value="paid")
        cb = self._weak_claim(attribute="payment_status", normalized_value="unpaid")
        p = _pair(ca, cb)
        self.assertFalse(_sv_needs_model(p, {"sv_comparable": True}))

    def test_weak_claims_no_anchor_no_exclusive_triggers_model(self):
        ca = self._weak_claim()
        cb = self._weak_claim()
        p = _pair(ca, cb)
        self.assertTrue(_sv_needs_model(p, {"sv_comparable": True}))


# ══════════════════════════════════════════════════════════════════════════════
# 5 — _sv_model_call (predict_nli mocked)
# ══════════════════════════════════════════════════════════════════════════════

class TestSvModelCall(unittest.TestCase):

    @staticmethod
    def _pair_with_text(text_a="first claim text here", text_b="second claim text here"):
        ca = _claim(original_text=text_a)
        cb = _claim(original_text=text_b)
        return _pair(ca, cb)

    def test_nli_unavailable_returns_none_flags(self):
        p = self._pair_with_text()
        with patch(
            "src.contradiction_engine.predict_nli",
            return_value={"available": False, "reason": "No model."},
        ):
            result = _sv_model_call(p)
        self.assertIsNone(result["sv_model_comparable"])
        self.assertIsNone(result["sv_model_weakness"])
        self.assertIsInstance(result["sv_model_reason"], str)
        self.assertTrue(len(result["sv_model_reason"]) > 0)

    def test_nli_neutral_sets_not_comparable(self):
        p = self._pair_with_text()
        with patch(
            "src.contradiction_engine.predict_nli",
            return_value={"available": True, "verdict": "neutral", "score": 0.9},
        ):
            result = _sv_model_call(p)
        self.assertFalse(result["sv_model_comparable"])
        self.assertFalse(result["sv_model_weakness"])

    def test_nli_weak_contradiction_sets_weakness(self):
        p = self._pair_with_text()
        weak_score = round(SV_NLI_STRONG_THRESHOLD - 0.1, 3)
        with patch(
            "src.contradiction_engine.predict_nli",
            return_value={"available": True, "verdict": "contradiction", "score": weak_score},
        ):
            result = _sv_model_call(p)
        self.assertTrue(result["sv_model_comparable"])
        self.assertTrue(result["sv_model_weakness"])

    def test_nli_strong_contradiction_no_weakness(self):
        p = self._pair_with_text()
        strong_score = round(SV_NLI_STRONG_THRESHOLD + 0.1, 3)
        with patch(
            "src.contradiction_engine.predict_nli",
            return_value={"available": True, "verdict": "contradiction", "score": strong_score},
        ):
            result = _sv_model_call(p)
        self.assertTrue(result["sv_model_comparable"])
        self.assertFalse(result["sv_model_weakness"])

    def test_nli_agreement_comparable_no_weakness(self):
        p = self._pair_with_text()
        with patch(
            "src.contradiction_engine.predict_nli",
            return_value={"available": True, "verdict": "agreement", "score": 0.8},
        ):
            result = _sv_model_call(p)
        self.assertTrue(result["sv_model_comparable"])
        self.assertFalse(result["sv_model_weakness"])

    def test_short_text_returns_none_flags_without_calling_model(self):
        p = self._pair_with_text(text_a="hi", text_b="ok")
        called = []
        with patch("src.contradiction_engine.predict_nli", side_effect=lambda *a: called.append(1)):
            result = _sv_model_call(p)
        self.assertEqual(called, [])
        self.assertIsNone(result["sv_model_comparable"])


# ══════════════════════════════════════════════════════════════════════════════
# 6 — Guard integration via _classify_pair
# ══════════════════════════════════════════════════════════════════════════════

class TestGuardIntegration(unittest.TestCase):

    # ── Guard A ───────────────────────────────────────────────────────────────

    def test_guard_a_both_uncertain_returns_neutral(self):
        ca = _claim(certainty="low", attribute="payment_status", normalized_value="paid")
        cb = _claim(modality="hearsay", attribute="payment_status", normalized_value="unpaid")
        p = _pair(ca, cb)
        result, debug = _classify_pair(p)
        self.assertIsNone(result)
        self.assertEqual(debug["verdict"], "insufficient_comparability")
        self.assertEqual(debug["stage"], "sv_filtered")

    def test_guard_a_temporal_mismatch_returns_neutral(self):
        ca = _claim(axis="time")
        cb = _claim(axis="general")
        p = _pair(ca, cb)
        result, debug = _classify_pair(p)
        self.assertIsNone(result)
        self.assertEqual(debug["verdict"], "insufficient_comparability")
        self.assertEqual(debug["stage"], "sv_filtered")

    def test_guard_a_observation_vs_fact_no_anchor_returns_neutral(self):
        ca = _strong_fact_claim(attribute="payment_status", normalized_value="paid")
        cb = _claim(negation_type="observation_negation")
        p = _pair(ca, cb)
        result, debug = _classify_pair(p)
        self.assertIsNone(result)
        self.assertEqual(debug["verdict"], "insufficient_comparability")
        self.assertEqual(debug["stage"], "sv_filtered")

    def test_unknown_observation_is_hidden_not_contradiction(self):
        ca = _strong_fact_claim(
            attribute="object_presence",
            normalized_value="with_item",
            entity="item",
            relation="object_presence",
            relation_group="object",
            axis="object",
            event_tag="object",
        )
        cb = _claim(
            attribute="object_presence",
            normalized_value="with_item",
            entity="item",
            relation="object_presence",
            relation_group="object",
            axis="object",
            event_tag="object",
            negation_type="observation_negation",
            polarity="negative",
        )
        p = _pair(ca, cb, similarity=0.95)
        result, debug = _classify_pair(p)
        self.assertIsNone(result)
        self.assertEqual(debug["verdict"], "unknown_observation")
        self.assertEqual(debug["comparability"], "unknown_observation")

    def test_debug_pair_includes_structural_fields(self):
        ca = _strong_fact_claim(attribute="payment_status", normalized_value="paid", entity="payment")
        cb = _strong_fact_claim(attribute="payment_status", normalized_value="unpaid", entity="payment", polarity="negative", negation_type="factual_negation")
        p = _pair(ca, cb, similarity=0.95)
        _, debug = _classify_pair(p)
        for key in ("comparability", "claim_type_a", "claim_type_b", "negation_type_a", "negation_type_b", "entity", "attribute", "normalized_value", "stage"):
            self.assertIn(key, debug)

    # ── Guard B ───────────────────────────────────────────────────────────────

    def test_guard_b_strong_symbolic_contradiction_survives(self):
        ca = _strong_fact_claim(
            attribute="payment_status",
            normalized_value="paid",
            entity="payment",
            relation="payment_status",
            relation_group="payment",
            axis="payment",
            event_tag="payment",
            polarity="positive",
        )
        cb = _strong_fact_claim(
            attribute="payment_status",
            normalized_value="paid",
            entity="payment",
            relation="payment_status",
            relation_group="payment",
            axis="payment",
            event_tag="payment",
            polarity="negative",
            negation_type="factual_negation",
        )
        p = _pair(ca, cb)
        result, debug = _classify_pair(p)
        # Both fact + high confidence → sv_suggestion = None → Guard B inactive
        self.assertIsNone(p["sv_suggestion"])
        self.assertIsNotNone(result)
        self.assertEqual(result["final"]["verdict"], "contradiction")

    def test_guard_b_does_not_fire_on_agreement_verdicts(self):
        ca = _claim(
            attribute="payment_status",
            normalized_value="paid",
            entity="payment",
            relation="payment_status",
            relation_group="payment",
            axis="payment",
            event_tag="payment",
            polarity="positive",
        )
        cb = _claim(
            certainty="low",
            modality="inferred",
            attribute="payment_status",
            normalized_value="paid",
            entity="payment",
            relation="payment_status",
            relation_group="payment",
            axis="payment",
            event_tag="payment",
            polarity="positive",
        )
        p = _pair(ca, cb, similarity=0.95)
        result, debug = _classify_pair(p)
        # sv_suggestion = "downgrade" but symbolic verdict is not "contradiction"
        self.assertEqual(p["sv_suggestion"], "downgrade")
        self.assertIsNone(result)

    # ── SVL inactive for strong cases ─────────────────────────────────────────

    def test_svl_is_transparent_for_both_strong_fact_claims(self):
        ca = _strong_fact_claim()
        cb = _strong_fact_claim()
        p = _pair(ca, cb)
        semantic_validator(p)
        self.assertIsNone(p["sv_suggestion"])
        self.assertEqual(p["sv_confidence"], "high")

    def test_model_not_called_when_strong_anchor_present(self):
        ca = _strong_fact_claim(attribute="payment_status", normalized_value="paid")
        cb = _strong_fact_claim(attribute="payment_status", normalized_value="unpaid")
        p = _pair(ca, cb)
        self.assertFalse(_sv_needs_model(p, {"sv_comparable": True}))

    # ── Model unavailability is fail-safe ─────────────────────────────────────

    def test_model_unavailable_does_not_crash_or_change_skip(self):
        ca = _claim(certainty="low", modality="opinion", confidence=0.2,
                    original_text="first long claim text that exceeds minimum")
        cb = _claim(certainty="low", modality="opinion", confidence=0.2,
                    original_text="second long claim text that exceeds minimum")
        p = _pair(ca, cb)
        with patch(
            "src.contradiction_engine.predict_nli",
            return_value={"available": False, "reason": "No model."},
        ):
            semantic_validator(p)
        # Both uncertainty → skip regardless of model availability
        self.assertEqual(p["sv_suggestion"], "skip")
        self.assertIn("sv_model_reason", p)


# ══════════════════════════════════════════════════════════════════════════════
# 7 — General-behavior: type matrix stability
# ══════════════════════════════════════════════════════════════════════════════

class TestTypeMatrixStability(unittest.TestCase):

    VALID_TYPES = ("core_fact", "inference/opinion", "observation_gap", "sequence", "description")

    @staticmethod
    def _claim_for_type(t: str) -> dict:
        if t == "core_fact":
            return _claim(certainty="high", modality="observed")
        if t == "inference/opinion":
            return _claim(certainty="low", modality="hearsay")
        if t == "observation_gap":
            return _claim(negation_type="observation_negation", certainty="high")
        if t == "sequence":
            return _claim(axis="time")
        return _claim(attribute="location")

    def test_classify_claim_type_always_returns_valid_type(self):
        valid = set(self.VALID_TYPES)
        for t in self.VALID_TYPES:
            c = self._claim_for_type(t)
            self.assertIn(_classify_claim_type(c), valid)

    def test_sv_are_comparable_always_returns_bool_and_str(self):
        valid = {"full", "partial", "insufficient_comparability", "unknown_observation"}
        for t_a in self.VALID_TYPES:
            for t_b in self.VALID_TYPES:
                ca = self._claim_for_type(t_a)
                cb = self._claim_for_type(t_b)
                p = {"claim_a": ca, "claim_b": cb}
                ok, reason = _sv_are_comparable(ca, cb, p)
                self.assertIn(ok, valid)
                self.assertIsInstance(reason, str)

    def test_semantic_validator_never_crashes(self):
        for t_a in self.VALID_TYPES:
            for t_b in self.VALID_TYPES:
                ca = self._claim_for_type(t_a)
                cb = self._claim_for_type(t_b)
                p = _pair(ca, cb)
                try:
                    semantic_validator(p)
                except Exception as exc:
                    self.fail(f"semantic_validator crashed for ({t_a}, {t_b}): {exc}")

    def test_semantic_validator_suggestion_always_valid(self):
        valid_suggestions = {None, "skip", "downgrade"}
        for t_a in self.VALID_TYPES:
            for t_b in self.VALID_TYPES:
                ca = self._claim_for_type(t_a)
                cb = self._claim_for_type(t_b)
                p = _pair(ca, cb)
                semantic_validator(p)
                self.assertIn(p["sv_suggestion"], valid_suggestions, msg=f"types=({t_a},{t_b})")


if __name__ == "__main__":
    unittest.main()
