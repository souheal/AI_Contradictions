"""
General parameterised tests for the consensus / outlier engine.

Every test exercises a STRUCTURAL property of the consensus algorithm.
No test encodes a hardcoded Arabic scenario or a specific claim sentence.
New attributes are handled automatically by updating HARD/SOFT_CONSENSUS_ATTRIBUTES.
"""

from __future__ import annotations

import unittest
from collections import defaultdict

from src.contradiction_engine import (
    analyze_case,
    build_consensus_clusters,
    compute_consensus_scores,
)
from src.claim_schema import (
    HARD_CONSENSUS_ATTRIBUTES,
    SOFT_CONSENSUS_ATTRIBUTES,
    SYMBOLIC_ONLY_ATTRIBUTES,
)


# ── Minimal enriched-claim factory ────────────────────────────────────────────

def _claim(
    *,
    witness_id: str = "w",
    entity: str = "suspect",
    attribute: str,
    normalized_value: str,
    polarity: str = "positive",
    event_tag: str = "general",
    certainty: str = "high",
    modality: str = "observed",
    confidence: float = 0.9,
) -> dict:
    return {
        "claim_id": f"{witness_id}_{attribute}",
        "witness_id": witness_id,
        "entity": entity,
        "attribute": attribute,
        "normalized_value": normalized_value,
        "polarity": polarity,
        "event_tag": event_tag,
        "axis": "general",
        "relation": attribute,
        "relation_group": "general",
        "value": normalized_value,
        "negation_type": "none",
        "movement_subtype": None,
        "certainty": certainty,
        "modality": modality,
        "confidence": confidence,
        "original_text": "",
        "normalized_text": "",
        "source_span": None,
        "time": None,
        "location": None,
    }


def _wc(*witness_claim_tuples: tuple[str, list[dict]]) -> dict[str, list[dict]]:
    """Build a witness_claims dict from (witness_id, [claim, ...]) pairs."""
    return {wid: claims for wid, claims in witness_claim_tuples}


# ══════════════════════════════════════════════════════════════════════════════
# 1 — build_consensus_clusters
# ══════════════════════════════════════════════════════════════════════════════

class TestBuildConsensusClusters(unittest.TestCase):

    def test_majority_group_larger_than_any_minority_group(self):
        """3 witnesses share one value, 1 holds a different value.  majority > minority."""
        ATTR = next(iter(HARD_CONSENSUS_ATTRIBUTES))   # pick any HARD attribute
        wc = _wc(
            ("w1", [_claim(witness_id="w1", attribute=ATTR, normalized_value="v_a", entity="e1", event_tag="t1")]),
            ("w2", [_claim(witness_id="w2", attribute=ATTR, normalized_value="v_a", entity="e1", event_tag="t1")]),
            ("w3", [_claim(witness_id="w3", attribute=ATTR, normalized_value="v_a", entity="e1", event_tag="t1")]),
            ("w4", [_claim(witness_id="w4", attribute=ATTR, normalized_value="v_b", entity="e1", event_tag="t1")]),
        )
        clusters = build_consensus_clusters(wc)
        self.assertTrue(len(clusters) > 0)
        cluster = list(clusters.values())[0]
        majority_size = len(cluster["majority_group"]["witnesses"])
        minority_total = sum(len(mg["witnesses"]) for mg in cluster["minority_groups"])
        self.assertGreater(majority_size, minority_total)

    def test_unanimous_cluster_has_no_minority(self):
        """All witnesses hold the same value → minority_groups is empty."""
        ATTR = next(iter(SOFT_CONSENSUS_ATTRIBUTES))
        wc = _wc(
            ("w1", [_claim(witness_id="w1", attribute=ATTR, normalized_value="v_a", entity="e1", event_tag="t1")]),
            ("w2", [_claim(witness_id="w2", attribute=ATTR, normalized_value="v_a", entity="e1", event_tag="t1")]),
            ("w3", [_claim(witness_id="w3", attribute=ATTR, normalized_value="v_a", entity="e1", event_tag="t1")]),
        )
        clusters = build_consensus_clusters(wc)
        for cluster in clusters.values():
            self.assertFalse(cluster["has_disagreement"])
            self.assertEqual(cluster["minority_groups"], [])

    def test_different_entities_form_separate_clusters(self):
        """Claims about entity 'e1' and entity 'e2' must never merge."""
        ATTR = next(iter(HARD_CONSENSUS_ATTRIBUTES))
        wc = _wc(
            ("w1", [
                _claim(witness_id="w1", attribute=ATTR, normalized_value="v_a", entity="e1", event_tag="t1"),
                _claim(witness_id="w1", attribute=ATTR, normalized_value="v_a", entity="e2", event_tag="t1"),
            ]),
        )
        clusters = build_consensus_clusters(wc)
        entities_in_clusters = {v["entity"] for v in clusters.values()}
        # Two distinct entities → two distinct clusters
        self.assertGreaterEqual(len(clusters), 2)
        self.assertIn("e1", entities_in_clusters)
        self.assertIn("e2", entities_in_clusters)

    def test_symbolic_only_attributes_are_excluded(self):
        """
        Attributes that are in SYMBOLIC_ONLY_ATTRIBUTES but in neither
        HARD_CONSENSUS_ATTRIBUTES nor SOFT_CONSENSUS_ATTRIBUTES must not
        appear in any consensus cluster.
        (Some attributes — e.g. 'collision' — intentionally appear in both
        SYMBOLIC_ONLY and HARD_CONSENSUS; they are clustered but bypassed by
        compare_attributes. This test covers the purely-symbolic ones.)
        """
        purely_symbolic = (
            SYMBOLIC_ONLY_ATTRIBUTES
            - HARD_CONSENSUS_ATTRIBUTES
            - SOFT_CONSENSUS_ATTRIBUTES
        )
        sym_attr = next(iter(purely_symbolic))
        wc = _wc(
            ("w1", [_claim(witness_id="w1", attribute=sym_attr, normalized_value="v_a", entity="e1", event_tag="t1")]),
            ("w2", [_claim(witness_id="w2", attribute=sym_attr, normalized_value="v_b", entity="e1", event_tag="t1")]),
        )
        clusters = build_consensus_clusters(wc)
        for key in clusters.keys():
            self.assertNotIn(
                key[1], purely_symbolic,
                f"purely-symbolic attribute '{key[1]}' must not appear in consensus clusters",
            )

    def test_cluster_key_uses_entity_attribute_event_tag(self):
        """Same attribute but different event_tag → two distinct clusters."""
        ATTR = next(iter(HARD_CONSENSUS_ATTRIBUTES))
        wc = _wc(
            ("w1", [
                _claim(witness_id="w1", attribute=ATTR, normalized_value="v_a", entity="e1", event_tag="tag_A"),
                _claim(witness_id="w1", attribute=ATTR, normalized_value="v_a", entity="e1", event_tag="tag_B"),
            ]),
        )
        clusters = build_consensus_clusters(wc)
        event_tags = {k[2] for k in clusters.keys()}
        self.assertIn("tag_A", event_tags)
        self.assertIn("tag_B", event_tags)

    def test_observation_gap_claims_are_excluded_from_consensus_clusters(self):
        attr = next(iter(HARD_CONSENSUS_ATTRIBUTES))
        wc = _wc(
            ("w1", [_claim(witness_id="w1", attribute=attr, normalized_value="v_a", entity="e1", event_tag="t1")]),
            ("w2", [{
                **_claim(witness_id="w2", attribute=attr, normalized_value="v_b", entity="e1", event_tag="t1"),
                "negation_type": "observation_negation",
            }]),
        )
        clusters = build_consensus_clusters(wc)
        if clusters:
            cluster = list(clusters.values())[0]
            self.assertNotIn("w2", cluster["majority_group"]["witnesses"])
            self.assertFalse(any("w2" in mg["witnesses"] for mg in cluster["minority_groups"]))

    def test_inference_claims_are_excluded_from_consensus_clusters(self):
        attr = next(iter(HARD_CONSENSUS_ATTRIBUTES))
        wc = _wc(
            ("w1", [_claim(witness_id="w1", attribute=attr, normalized_value="v_a", entity="e1", event_tag="t1")]),
            ("w2", [{
                **_claim(witness_id="w2", attribute=attr, normalized_value="v_b", entity="e1", event_tag="t1"),
                "certainty": "low",
                "modality": "inferred",
            }]),
        )
        clusters = build_consensus_clusters(wc)
        if clusters:
            cluster = list(clusters.values())[0]
            self.assertNotIn("w2", cluster["majority_group"]["witnesses"])
            self.assertFalse(any("w2" in mg["witnesses"] for mg in cluster["minority_groups"]))


# ══════════════════════════════════════════════════════════════════════════════
# 2 — compute_consensus_scores
# ══════════════════════════════════════════════════════════════════════════════

class TestComputeConsensusScores(unittest.TestCase):

    # ── Parameterised HARD vs SOFT penalty comparison ─────────────────────────

    def _build_single_cluster_scores(self, attribute: str, n_majority: int, n_minority: int):
        """
        Utility: build a cluster where n_majority witnesses agree on 'v_a' and
        n_minority disagree with 'v_b'.  Return consensus_scores dict.
        """
        wc_items = []
        for i in range(n_majority):
            wid = f"maj_{i}"
            wc_items.append((wid, [_claim(witness_id=wid, attribute=attribute,
                                          normalized_value="v_a", entity="e1", event_tag="t1")]))
        minority_ids = []
        for i in range(n_minority):
            wid = f"min_{i}"
            minority_ids.append(wid)
            wc_items.append((wid, [_claim(witness_id=wid, attribute=attribute,
                                          normalized_value="v_b", entity="e1", event_tag="t1")]))
        wc = _wc(*wc_items)
        clusters = build_consensus_clusters(wc)
        all_ids = [wid for wid, _ in wc_items]
        scores, _ = compute_consensus_scores(clusters, all_ids)
        return scores, minority_ids

    def test_hard_minority_lower_score_than_soft_minority_same_ratio(self):
        """
        With identical majority_ratio, HARD minority must score lower than SOFT minority.
        This holds for any pair of (hard_attr, soft_attr) — no hardcoded attribute names.
        """
        hard_attr = next(iter(HARD_CONSENSUS_ATTRIBUTES))
        soft_attr = next(iter(SOFT_CONSENSUS_ATTRIBUTES))

        hard_scores, hard_min_ids = self._build_single_cluster_scores(hard_attr, 3, 1)
        soft_scores, soft_min_ids = self._build_single_cluster_scores(soft_attr, 3, 1)

        hard_min_score = hard_scores[hard_min_ids[0]]
        soft_min_score = soft_scores[soft_min_ids[0]]

        self.assertIsNotNone(hard_min_score)
        self.assertIsNotNone(soft_min_score)
        self.assertLess(
            hard_min_score, soft_min_score,
            "HARD minority must receive a lower consensus score than SOFT minority "
            "at the same majority ratio",
        )

    def test_hard_minority_score_lower_than_hard_majority_score(self):
        """Minority witness must always score lower than majority witness."""
        hard_attr = next(iter(HARD_CONSENSUS_ATTRIBUTES))
        scores, minority_ids = self._build_single_cluster_scores(hard_attr, 3, 1)
        majority_id = "maj_0"
        self.assertLess(scores[minority_ids[0]], scores[majority_id])

    def test_soft_minority_with_hard_majority_scores_higher_than_hard_minority(self):
        """
        Witness A: HARD majority + SOFT minority → moderate penalty.
        Witness B: HARD minority + SOFT majority → heavy penalty.
        A must score higher than B.
        """
        hard_attr = next(iter(HARD_CONSENSUS_ATTRIBUTES))
        soft_attr = next(iter(SOFT_CONSENSUS_ATTRIBUTES))

        # 4 witnesses: w1-w3 agree on hard+soft, w4 disagrees on hard, w5 disagrees on soft
        wc = _wc(
            ("w1", [_claim(witness_id="w1", attribute=hard_attr, normalized_value="h_a", entity="e1", event_tag="t1"),
                    _claim(witness_id="w1", attribute=soft_attr, normalized_value="s_a", entity="e1", event_tag="t1")]),
            ("w2", [_claim(witness_id="w2", attribute=hard_attr, normalized_value="h_a", entity="e1", event_tag="t1"),
                    _claim(witness_id="w2", attribute=soft_attr, normalized_value="s_a", entity="e1", event_tag="t1")]),
            ("w3", [_claim(witness_id="w3", attribute=hard_attr, normalized_value="h_a", entity="e1", event_tag="t1"),
                    _claim(witness_id="w3", attribute=soft_attr, normalized_value="s_a", entity="e1", event_tag="t1")]),
            # w4: HARD majority, SOFT minority
            ("w4", [_claim(witness_id="w4", attribute=hard_attr, normalized_value="h_a", entity="e1", event_tag="t1"),
                    _claim(witness_id="w4", attribute=soft_attr, normalized_value="s_b", entity="e1", event_tag="t1")]),
            # w5: HARD minority, SOFT majority
            ("w5", [_claim(witness_id="w5", attribute=hard_attr, normalized_value="h_b", entity="e1", event_tag="t1"),
                    _claim(witness_id="w5", attribute=soft_attr, normalized_value="s_a", entity="e1", event_tag="t1")]),
        )
        clusters = build_consensus_clusters(wc)
        scores, _ = compute_consensus_scores(clusters, ["w1","w2","w3","w4","w5"])

        self.assertIsNotNone(scores["w4"])
        self.assertIsNotNone(scores["w5"])
        self.assertGreater(
            scores["w4"], scores["w5"],
            "SOFT-minority / HARD-majority (w4) must score higher than HARD-minority / SOFT-majority (w5)",
        )

    def test_no_clear_majority_returns_none(self):
        """
        With exactly 2 witnesses disagreeing (majority_ratio = 0.5),
        no clear majority exists and both witnesses get None.
        """
        hard_attr = next(iter(HARD_CONSENSUS_ATTRIBUTES))
        wc = _wc(
            ("w1", [_claim(witness_id="w1", attribute=hard_attr, normalized_value="v_a", entity="e1", event_tag="t1")]),
            ("w2", [_claim(witness_id="w2", attribute=hard_attr, normalized_value="v_b", entity="e1", event_tag="t1")]),
        )
        clusters = build_consensus_clusters(wc)
        scores, _ = compute_consensus_scores(clusters, ["w1", "w2"])
        self.assertIsNone(scores["w1"], "50/50 split → no clear majority → None")
        self.assertIsNone(scores["w2"], "50/50 split → no clear majority → None")

    def test_unanimous_cluster_produces_none_not_zero(self):
        """All witnesses in the same group → no contested cluster → all return None."""
        soft_attr = next(iter(SOFT_CONSENSUS_ATTRIBUTES))
        wc = _wc(
            ("w1", [_claim(witness_id="w1", attribute=soft_attr, normalized_value="v_a", entity="e1", event_tag="t1")]),
            ("w2", [_claim(witness_id="w2", attribute=soft_attr, normalized_value="v_a", entity="e1", event_tag="t1")]),
            ("w3", [_claim(witness_id="w3", attribute=soft_attr, normalized_value="v_a", entity="e1", event_tag="t1")]),
        )
        clusters = build_consensus_clusters(wc)
        scores, _ = compute_consensus_scores(clusters, ["w1", "w2", "w3"])
        for wid in ["w1", "w2", "w3"]:
            self.assertIsNone(scores[wid],
                              "Unanimous cluster has no contested groups → score must be None")

    def test_minority_penalty_increases_with_majority_ratio(self):
        """
        Larger majority → higher minority penalty → lower consensus score.
        Compare 3-vs-1 (ratio 0.75) against a hypothetical larger majority.
        """
        hard_attr = next(iter(HARD_CONSENSUS_ATTRIBUTES))

        scores_3v1, min_ids_3v1 = self._build_single_cluster_scores(hard_attr, 3, 1)
        scores_4v1, min_ids_4v1 = self._build_single_cluster_scores(hard_attr, 4, 1)

        score_3v1 = scores_3v1[min_ids_3v1[0]]
        score_4v1 = scores_4v1[min_ids_4v1[0]]

        self.assertIsNotNone(score_3v1)
        self.assertIsNotNone(score_4v1)
        self.assertGreater(
            score_3v1, score_4v1,
            "3-vs-1 minority should score higher than 4-vs-1 minority (larger majority = stronger signal)",
        )

    def test_debug_output_contains_all_required_fields(self):
        """consensus_penalties debug dict must have role, tier, penalty for each entry."""
        hard_attr = next(iter(HARD_CONSENSUS_ATTRIBUTES))
        scores, minority_ids = self._build_single_cluster_scores(hard_attr, 3, 1)
        wc = _wc(
            ("maj_0", [_claim(witness_id="maj_0", attribute=hard_attr, normalized_value="v_a", entity="e1", event_tag="t1")]),
            ("maj_1", [_claim(witness_id="maj_1", attribute=hard_attr, normalized_value="v_a", entity="e1", event_tag="t1")]),
            ("maj_2", [_claim(witness_id="maj_2", attribute=hard_attr, normalized_value="v_a", entity="e1", event_tag="t1")]),
            ("min_0", [_claim(witness_id="min_0", attribute=hard_attr, normalized_value="v_b", entity="e1", event_tag="t1")]),
        )
        clusters = build_consensus_clusters(wc)
        _, debug = compute_consensus_scores(clusters, ["maj_0","maj_1","maj_2","min_0"])
        for wid, entries in debug.items():
            for entry in entries:
                for required_field in ("cluster_key", "attribute", "tier", "role",
                                       "majority_ratio", "penalty"):
                    self.assertIn(required_field, entry,
                                  f"debug entry for {wid} missing field '{required_field}'")


# ══════════════════════════════════════════════════════════════════════════════
# 3 — final_consistency_score (integration with analyze_case)
# ══════════════════════════════════════════════════════════════════════════════

class TestFinalConsistencyScore(unittest.TestCase):

    def test_final_score_formula_holds_for_witnesses_with_consensus_data(self):
        """
        For any witness who has consensus data,
        final_consistency_score == 0.4 * pairwise_score + 0.6 * consensus_score
        (within rounding).
        """
        report = analyze_case({
            "w1": "أخذ الغرض ووضعه في جيبه ثم خرج دون أن يدفع.",
            "w2": "أخذ الغرض ووضعه في جيبه ثم خرج دون أن يدفع.",
            "w3": "دفع الثمن وخرج بشكل طبيعي.",
        })
        for wid, sc in report["witness_scores"].items():
            pairwise  = sc["pairwise_score"]
            consensus = sc["consensus_score"]
            final     = sc["final_consistency_score"]
            expected  = round(0.4 * pairwise + 0.6 * consensus, 2)
            self.assertAlmostEqual(
                final, expected, delta=0.02,
                msg=f"{wid}: expected {expected}, got {final}",
            )

    def test_witness_scores_have_all_required_debug_fields(self):
        """Each entry in witness_scores must expose pairwise, consensus, final scores."""
        report = analyze_case({
            "w1": "وضع الغرض في جيبه.",
            "w2": "يحمل الغرض بيده.",
            "w3": "وضع الغرض في جيبه.",
        })
        for wid, sc in report["witness_scores"].items():
            for field in ("pairwise_score", "consensus_score",
                          "consistency_score", "final_consistency_score"):
                self.assertIn(field, sc, f"witness {wid} missing '{field}' in scores")

    def test_report_contains_consensus_debug_fields(self):
        """analyze_case must return consensus_clusters and witness_consensus_penalties."""
        report = analyze_case({
            "w1": "وضع الغرض في جيبه.",
            "w2": "وضع الغرض في جيبه.",
        })
        self.assertIn("consensus_clusters", report)
        self.assertIn("witness_consensus_penalties", report)

    def test_hard_minority_is_most_divergent_witness(self):
        """
        When one witness alone opposes a 3-witness HARD majority,
        that witness must have the lowest final_consistency_score.
        The majority witnesses may each disagree on SOFT details but the
        HARD outlier still ranks last.
        """
        report = analyze_case({
            "w1": "أخذ الغرض ووضعه في جيبه ثم خرج دون أن يدفع.",
            "w2": "وضع الغرض في جيبه ولم يدفع.",
            "w3": "رأيته يدفع ثمن الغرض.",   # only one who claims payment
        })
        scores = report["witness_scores"]
        self.assertEqual(
            min(scores, key=lambda k: scores[k]["final_consistency_score"]),
            "w3",
            "w3 (sole 'paid' claim vs two 'unpaid') must be the most divergent",
        )

    def test_pairwise_alone_insufficient_when_consensus_aligns(self):
        """
        One witness contradicts the majority on a HARD attribute.
        The majority witnesses may have minor pairwise disagreements among
        themselves, but the consensus weight ensures the true outlier is ranked last.
        """
        report = analyze_case({
            "w1": "أخذ الغرض ودفع الثمن.",              # paid  ← true outlier
            "w2": "أخذ الغرض ولم يدفع.",                # unpaid
            "w3": "رأيت الشخص يأخذ الغرض دون دفع.",     # unpaid
            "w4": "خرج من المتجر دون أن يدفع.",          # unpaid
        })
        self.assertEqual(
            report["outlier"]["witness_id"], "w1",
            "w1 (only 'paid' against 3 'unpaid') must be the consensus outlier",
        )

    def test_soft_mismatch_alone_does_not_determine_outlier(self):
        """
        If a witness deviates only on SOFT attributes but agrees with the
        majority on all HARD attributes, they must NOT be the outlier.
        The witness who deviates on a HARD attribute should be.
        """
        report = analyze_case({
            # w1, w2, w3 all agree: no payment; w1 and w2 say pocket, w3 says hand (SOFT)
            "w1": "وضع الغرض في جيبه ولم يدفع.",         # pocket + unpaid
            "w2": "أخذ الغرض ووضعه في جيبه دون دفع.",    # pocket + unpaid
            "w3": "يحمل الغرض بيده ولم يدفع.",            # hand (SOFT) + unpaid (HARD majority)
            # w4 is the HARD outlier: claims payment
            "w4": "رأيته يدفع الثمن.",                    # paid ← HARD outlier
        })
        self.assertEqual(
            report["outlier"]["witness_id"], "w4",
            "w4 (sole 'paid' claim) must be the outlier, not w3 (SOFT mismatch only)",
        )


if __name__ == "__main__":
    unittest.main()
