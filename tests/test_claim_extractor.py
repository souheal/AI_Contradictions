"""
General structural tests for claim_extractor.py.

Tests assert SEMANTIC FIELDS (axis, relation, subject, modality, etc.),
NOT hardcoded scenario output.  Multiple Arabic phrasings are tested per
category to verify general extraction, not pattern-matching to one example.
"""

from __future__ import annotations

import unittest

from src.claim_extractor import extract_claims_from_testimony, process_testimony


def _first_claim(testimony: str) -> dict:
    return extract_claims_from_testimony(testimony, witness_id="w1")[0]


def _claims(testimony: str) -> list[dict]:
    return extract_claims_from_testimony(testimony, witness_id="w1")


# ══════════════════════════════════════════════════════════════════════════════
# 1 — Arrival / late-observer claims
# ══════════════════════════════════════════════════════════════════════════════

class TestArrivalAfterEvent(unittest.TestCase):

    ARRIVAL_PHRASES = [
        "وصلت بعد دقائق",
        "وصلت لاحقاً",
        "وصل بعد دقائق",
        "دخلت بعد الحادث",
        "جئت بعد الواقعة",
        "حضرت بعد الحادثة",
        "وصلت بعد فترة",
        "حضر بعد دقائق",
        "وصلت بعد ما حدث",
    ]

    def _assert_arrival_fields(self, testimony: str) -> None:
        claim = _first_claim(testimony)
        self.assertEqual(
            claim["axis"], "time",
            f"'{testimony}': expected axis='time', got '{claim['axis']}'",
        )
        self.assertEqual(
            claim["relation"], "time",
            f"'{testimony}': expected relation='time', got '{claim['relation']}'",
        )
        self.assertEqual(
            claim["relation_group"], "time",
            f"'{testimony}': expected relation_group='time', got '{claim['relation_group']}'",
        )
        self.assertEqual(
            claim["event_tag"], "time",
            f"'{testimony}': expected event_tag='time', got '{claim['event_tag']}'",
        )
        self.assertEqual(
            claim["subject"], "witness",
            f"'{testimony}': expected subject='witness', got '{claim['subject']}'",
        )

    def test_multiple_arrival_phrasings_produce_time_claim(self):
        for phrase in self.ARRIVAL_PHRASES:
            with self.subTest(phrase=phrase):
                self._assert_arrival_fields(phrase)

    def test_arrival_has_temporal_attribute_after_enrichment(self):
        claim = _first_claim("وصلت بعد دقائق")
        self.assertEqual(claim.get("attribute"), "temporal")

    def test_arrival_with_حادث_is_not_classified_as_collision(self):
        """'دخلت بعد الحادث' contains 'حادث' but must be time, not collision."""
        claim = _first_claim("دخلت بعد الحادث")
        self.assertNotEqual(claim["axis"], "action")
        self.assertNotEqual(claim["relation"], "collision")
        self.assertEqual(claim["axis"], "time")

    def test_arrival_with_واقعة_is_not_classified_as_collision(self):
        claim = _first_claim("جئت بعد الواقعة")
        self.assertEqual(claim["axis"], "time")
        self.assertNotEqual(claim["relation"], "collision")

    def test_normal_دخل_without_بعد_stays_movement(self):
        """'دخل المستودع' must NOT be classified as arrival — no 'بعد' follow-up."""
        claim = _first_claim("دخل المستودع")
        self.assertNotEqual(claim["axis"], "time")


# ══════════════════════════════════════════════════════════════════════════════
# 2 — Uncertainty / limited-observation claims
# ══════════════════════════════════════════════════════════════════════════════

class TestUncertaintyLimitedObservation(unittest.TestCase):

    UNCERTAINTY_PHRASES = [
        "لا أستطيع الجزم",
        "لم أتمكن من التأكد",
        "لا أعلم إن كان",
        "لا أعرف إن كان",
        "لم أرَ بوضوح",
        "لم ألاحظ بوضوح",
        "لم أشاهد بوضوح",
        "غير متأكد",
        "لم أتأكد",
        "لم أستطع التأكد",
    ]

    def _assert_uncertain_fields(self, testimony: str) -> None:
        claim = _first_claim(testimony)
        self.assertEqual(
            claim["modality"], "uncertain",
            f"'{testimony}': expected modality='uncertain', got '{claim['modality']}'",
        )
        self.assertEqual(
            claim["certainty"], "low",
            f"'{testimony}': expected certainty='low', got '{claim['certainty']}'",
        )

    def test_multiple_uncertainty_phrasings_produce_uncertain_modality(self):
        for phrase in self.UNCERTAINTY_PHRASES:
            with self.subTest(phrase=phrase):
                self._assert_uncertain_fields(phrase)

    def test_uncertainty_does_not_become_factual_negation(self):
        """Uncertainty claims must NOT set negation_type='factual_negation'."""
        for phrase in self.UNCERTAINTY_PHRASES:
            with self.subTest(phrase=phrase):
                claim = _first_claim(phrase)
                self.assertNotEqual(
                    claim["negation_type"], "factual_negation",
                    f"'{phrase}': must not be factual_negation",
                )

    def test_observation_negation_phrases_set_observation_negation_type(self):
        """'لم أرَ بوضوح' and 'لم ألاحظ بوضوح' must set negation_type=observation_negation."""
        obs_phrases = ["لم أرَ بوضوح", "لم ألاحظ بوضوح", "لم أشاهد بوضوح"]
        for phrase in obs_phrases:
            with self.subTest(phrase=phrase):
                claim = _first_claim(phrase)
                self.assertEqual(
                    claim["negation_type"], "observation_negation",
                    f"'{phrase}': expected observation_negation, got '{claim['negation_type']}'",
                )

    def test_uncertainty_certainty_is_low_not_high(self):
        """No uncertainty phrase may produce certainty='high'."""
        for phrase in self.UNCERTAINTY_PHRASES:
            with self.subTest(phrase=phrase):
                claim = _first_claim(phrase)
                self.assertNotEqual(claim["certainty"], "high")


# ══════════════════════════════════════════════════════════════════════════════
# 3 — Weapon / object claims
# ══════════════════════════════════════════════════════════════════════════════

class TestWeaponObjectClaims(unittest.TestCase):

    WEAPON_PRESENT_PHRASES = [
        "يحمل سكين",
        "يحمل سلاح",
        "يمسك الأداة",
        "أخرج شيئاً حاداً",
        "معه سكين",
        "بيده سكين",
    ]

    WEAPON_ABSENT_PHRASES = [
        "لم أرَ أي سكين",
        "لم ألاحظ وجود أداة",
        "لم أشاهد أي سلاح",
        "لا يوجد سكين",
    ]

    def _assert_weapon_fields(self, testimony: str, present: bool) -> None:
        claim = _first_claim(testimony)
        self.assertEqual(
            claim["relation_group"], "object",
            f"'{testimony}': expected relation_group='object', got '{claim['relation_group']}'",
        )
        self.assertEqual(
            claim["axis"], "object",
            f"'{testimony}': expected axis='object', got '{claim['axis']}'",
        )
        self.assertEqual(
            claim["event_tag"], "weapon",
            f"'{testimony}': expected event_tag='weapon', got '{claim['event_tag']}'",
        )
        self.assertEqual(
            claim["entity"], "item",
            f"'{testimony}': expected entity='item', got '{claim['entity']}'",
        )
        if present:
            self.assertEqual(
                claim["value"], "weapon_present",
                f"'{testimony}': expected value='weapon_present', got '{claim['value']}'",
            )
        else:
            self.assertEqual(
                claim["value"], "weapon_absent",
                f"'{testimony}': expected value='weapon_absent', got '{claim['value']}'",
            )

    def test_weapon_presence_phrasings(self):
        for phrase in self.WEAPON_PRESENT_PHRASES:
            with self.subTest(phrase=phrase):
                self._assert_weapon_fields(phrase, present=True)

    def test_weapon_absence_phrasings(self):
        for phrase in self.WEAPON_ABSENT_PHRASES:
            with self.subTest(phrase=phrase):
                self._assert_weapon_fields(phrase, present=False)

    def test_weapon_claim_axis_is_object_not_action(self):
        """Weapon claims must not fall through to generic_action."""
        for phrase in self.WEAPON_PRESENT_PHRASES + self.WEAPON_ABSENT_PHRASES:
            with self.subTest(phrase=phrase):
                claim = _first_claim(phrase)
                self.assertNotEqual(claim["axis"], "action")
                self.assertNotEqual(claim["relation"], "general_action")

    def test_weapon_plus_speed_preserves_both_claims(self):
        """'يحمل سكين بسرعة': primary=weapon, derived speed claim must also exist."""
        claims = _claims("يحمل سكين بسرعة")
        relations = [c["relation"] for c in claims]
        axes = [c["axis"] for c in claims]
        event_tags = [c["event_tag"] for c in claims]
        self.assertIn("weapon", event_tags, "weapon claim must be present")
        self.assertIn("object", axes, "object axis must be present")
        # Speed/movement derived claim should also be present
        self.assertTrue(
            any(c["axis"] == "movement" or c.get("event_tag") == "movement" for c in claims),
            f"speed/movement claim must also be extracted; got relations={relations}",
        )

    def test_bag_without_weapon_word_is_not_weapon_claim(self):
        """'يحمل حقيبة' must NOT be classified as a weapon claim."""
        claim = _first_claim("يحمل حقيبة سوداء بيده")
        self.assertNotEqual(claim["event_tag"], "weapon")

    def test_box_without_weapon_word_is_not_weapon_claim(self):
        """'يحمل صندوقا' must NOT be classified as a weapon claim."""
        claim = _first_claim("يحمل صندوقا")
        self.assertNotEqual(claim["event_tag"], "weapon")


# ══════════════════════════════════════════════════════════════════════════════
# 4 — Priority: specific extractors win over generic_action
# ══════════════════════════════════════════════════════════════════════════════

class TestSpecificExtractorPriority(unittest.TestCase):

    def test_arrival_containing_حادث_is_not_collision(self):
        """The word 'حادث' inside an arrival phrase must not trigger collision."""
        claim = _first_claim("وصلت بعد الحادث")
        self.assertNotEqual(claim["relation"], "collision")
        self.assertEqual(claim["relation"], "time")

    def test_uncertainty_phrase_does_not_become_general_action_with_high_certainty(self):
        """Uncertainty claims must have certainty='low', never 'high'."""
        claim = _first_claim("لا أستطيع الجزم")
        self.assertEqual(claim["certainty"], "low")
        self.assertNotEqual(claim["certainty"], "high")

    def test_weapon_claim_wins_over_speed_as_primary(self):
        """When weapon and speed coexist, weapon is the primary claim."""
        claims = _claims("أخرج سكيناً بسرعة")
        primary = claims[0]
        self.assertEqual(primary["event_tag"], "weapon")
        self.assertEqual(primary["axis"], "object")

    def test_arrival_claim_subject_is_witness(self):
        """All arrival phrasings must mark subject as 'witness'."""
        for phrase in ["وصلت بعد دقائق", "دخلت بعد الحادث", "حضرت بعد الحادثة"]:
            with self.subTest(phrase=phrase):
                claim = _first_claim(phrase)
                self.assertEqual(claim["subject"], "witness")

    def test_uncertainty_claim_has_low_confidence(self):
        """Uncertainty claims must have lower confidence than factual ones."""
        uncertain = _first_claim("لا أستطيع الجزم")
        factual = _first_claim("دفع ثمن البضاعة")
        self.assertLess(uncertain["confidence"], factual["confidence"])


if __name__ == "__main__":
    unittest.main()
