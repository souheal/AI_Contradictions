import json
import os
import unittest

from config import FINAL_AGREEMENT_THRESHOLD, FINAL_CONTRADICTION_THRESHOLD, OUTPUT_DIR
from src.claim_extractor import process_testimony
from src.contradiction_engine import analyze_case


def verdict_count(report, verdict):
    return len([item for item in report["all_results"] if item["final"]["verdict"] == verdict])


class PipelineTests(unittest.TestCase):
    def test_atomic_extraction_and_schema(self):
        testimony = "أخذ علبة ووضعها في جيبه ثم توجه نحو الباب دون أن يدفع."
        claims = process_testimony(testimony, witness_id="w1")["claims"]
        self.assertEqual(len(claims), 4)
        self.assertEqual(
            [claim["relation"] for claim in claims],
            ["object_action", "concealment", "movement_target", "payment_status"],
        )
        self.assertTrue(all("claim_id" in claim for claim in claims))
        self.assertTrue(all("source_span" in claim for claim in claims))

    def test_complex_sentence_is_split_into_atomic_claims(self):
        testimony = "رأيت رجلاً يرتدي قميصاً أبيض يخرج بسرعة من الباب الرئيسي ويحمل حقيبة سوداء بيده."
        claims = process_testimony(testimony, witness_id="w1")["claims"]
        relations = [claim["relation"] for claim in claims]
        self.assertIn("clothing", relations)
        self.assertIn("movement_state", relations)
        self.assertIn("speed", relations)
        self.assertIn("object_presence", relations)

    def test_direct_negation_contradiction(self):
        report = analyze_case(
            {
                "w1": "الشخص دفع ثمن الغرض.",
                "w2": "الشخص لم يدفع ثمن الغرض.",
            }
        )
        self.assertGreaterEqual(verdict_count(report, "contradiction"), 1)

    def test_descriptive_conflict(self):
        report = analyze_case(
            {
                "w1": "كان الرجل طويلا.",
                "w2": "كان الرجل قصيرا.",
            }
        )
        self.assertGreaterEqual(verdict_count(report, "contradiction"), 1)

    def test_time_conflict(self):
        report = analyze_case(
            {
                "w1": "دخل الساعة 10 مساء.",
                "w2": "دخل الساعة 11 مساء.",
            }
        )
        self.assertGreaterEqual(verdict_count(report, "contradiction"), 1)

    def test_location_perspective_difference(self):
        report = analyze_case(
            {
                "w1": "كان داخل المتجر.",
                "w2": "كان خارج المتجر.",
            }
        )
        self.assertEqual(verdict_count(report, "contradiction"), 0)

    def test_location_north_south_conflict(self):
        report = analyze_case(
            {
                "w1": "كان شمال المطعم.",
                "w2": "كان جنوب المطعم.",
            }
        )
        self.assertGreaterEqual(verdict_count(report, "contradiction"), 1)

    def test_non_contradictory_difference(self):
        report = analyze_case(
            {
                "w1": "أخذ علبة صغيرة.",
                "w2": "أخذ شيئا صغيرا.",
            }
        )
        self.assertEqual(verdict_count(report, "contradiction"), 0)

    def test_sequence_compatible_events_are_not_contradictions(self):
        report = analyze_case(
            {
                "w1": "خرج من البنك.",
                "w2": "ركب سيارة زرقاء.",
            }
        )
        self.assertEqual(verdict_count(report, "contradiction"), 0)
        self.assertEqual(verdict_count(report, "possible_contradiction"), 0)

    def test_dark_bag_agrees_with_black_bag(self):
        report = analyze_case(
            {
                "w1": "كان يحمل حقيبة سوداء.",
                "w2": "كان يحمل حقيبة داكنة.",
            }
        )
        self.assertGreaterEqual(verdict_count(report, "agreement"), 1)

    def test_bag_vs_without_bag_is_contradiction(self):
        report = analyze_case(
            {
                "w1": "كان يحمل حقيبة.",
                "w2": "كان بدون حقيبة.",
            }
        )
        self.assertGreaterEqual(verdict_count(report, "contradiction"), 1)

    def test_blue_car_vs_red_car_is_contradiction(self):
        report = analyze_case(
            {
                "w1": "ركب سيارة زرقاء.",
                "w2": "ركب سيارة حمراء.",
            }
        )
        self.assertGreaterEqual(verdict_count(report, "contradiction"), 1)

    def test_enter_then_exit_is_sequence_support(self):
        report = analyze_case(
            {
                "w1": "دخل المستودع.",
                "w2": "بعد دقائق خرج من المستودع.",
            }
        )
        self.assertGreaterEqual(verdict_count(report, "sequence_support"), 1)

    def test_fast_vs_calm_movement_is_neutral(self):
        report = analyze_case(
            {
                "w1": "خرج بسرعة.",
                "w2": "يسير بهدوء.",
            }
        )
        self.assertEqual(verdict_count(report, "possible_contradiction"), 0)
        self.assertEqual(verdict_count(report, "contradiction"), 0)

    def test_back_door_entry_vs_observation_negation_is_unknown_observation(self):
        report = analyze_case(
            {
                "w1": "دخل من الباب الخلفي.",
                "w2": "لم أره يدخل من الباب الخلفي.",
            }
        )
        self.assertEqual(verdict_count(report, "possible_contradiction"), 0)
        self.assertEqual(verdict_count(report, "contradiction"), 0)

    def test_exit_vs_did_not_see_enter_is_neutral(self):
        report = analyze_case(
            {
                "w1": "خرج من المستودع.",
                "w2": "لم أره يدخل.",
            }
        )
        self.assertEqual(verdict_count(report, "contradiction"), 0)
        self.assertEqual(verdict_count(report, "possible_contradiction"), 0)

    def test_direction_conflict_is_possible_or_contradiction(self):
        report = analyze_case(
            {
                "w1": "غادر نحو الزقاق.",
                "w2": "يمشي باتجاه الشارع الرئيسي.",
            }
        )
        self.assertGreaterEqual(verdict_count(report, "possible_contradiction") + verdict_count(report, "contradiction"), 1)

    def test_run_vs_walk_calm_is_neutral(self):
        report = analyze_case(
            {
                "w1": "ركض.",
                "w2": "مشى بهدوء.",
            }
        )
        self.assertEqual(verdict_count(report, "possible_contradiction"), 0)
        self.assertEqual(verdict_count(report, "contradiction"), 0)

    def test_box_presence_negation_stays_contradiction(self):
        report = analyze_case(
            {
                "w1": "كان يحمل صندوقا.",
                "w2": "لا يحمل صندوقا.",
            }
        )
        self.assertGreaterEqual(verdict_count(report, "contradiction"), 1)

    def test_box_presence_is_extracted_as_object_presence(self):
        claims_positive = process_testimony("كان يحمل صندوقا.", witness_id="w1")["claims"]
        claims_negative = process_testimony("لم يكن يحمل أي صندوق.", witness_id="w2")["claims"]
        self.assertTrue(any(claim["relation"] == "object_presence" and claim["value"] == "box" for claim in claims_positive))
        self.assertTrue(any(claim["relation"] == "object_presence" and claim["value"] == "without_box" for claim in claims_negative))

    def test_opinion_claim_marked_uncertain(self):
        claim = process_testimony("أعتقد أنه كان يحاول السرقة.", witness_id="w1")["claims"][0]
        self.assertEqual(claim["certainty"], "low")
        self.assertEqual(claim["modality"], "opinion")

    def test_uncertain_claim_does_not_create_strong_result(self):
        report = analyze_case(
            {
                "w1": "أعتقد أنه كان متجهًا إلى الصندوق.",
                "w2": "كان متجهًا إلى الصندوق.",
            }
        )
        self.assertEqual(verdict_count(report, "contradiction"), 0)
        for item in report["agreements"]:
            self.assertLess(item["final"]["final_score"], FINAL_AGREEMENT_THRESHOLD)
        self.assertTrue(
            not report["agreements"] or all(item["final"]["final_score"] < FINAL_CONTRADICTION_THRESHOLD for item in report["agreements"])
        )

    def test_late_observational_witness_is_labeled_inconclusive(self):
        report = analyze_case(
            {
                "w1": "سقط الرجل وتم طعنه.",
                "w2": "وصلت بعد دقائق ولم أشاهد ما حدث.",
            }
        )
        self.assertEqual(report["witness_scores"]["w2"]["reliability_label"], "غير حاسم")

    def test_outlier_detection_for_smart_false_witness(self):
        report = analyze_case(
            {
                "w1": "أخذ علبة ووضعها في جيبه ثم توجه نحو الباب ولم يدفع. كانت هناك محاولة سرقة.",
                "w2": "حمل الغرض ووضعه في جيبه ثم اتجه إلى الباب دون أن يدفع. كانت محاولة سرقة واضحة.",
                "w3": "أخذ شيئا وأخفاه في جيبه ثم كان متجها إلى المخرج ولم يدفع. هذه محاولة سرقة.",
                "w4": "لم يخف شيئا وكان متجها إلى الصندوق ولم تكن هناك محاولة سرقة.",
            }
        )
        self.assertEqual(report["outlier"]["witness_id"], "w4")
        contradiction_axes = {item["axis"] for item in report["contradictions"] if "w4" in (item["witness_a"], item["witness_b"])}
        self.assertIn("theft_attempt", contradiction_axes)
        self.assertNotIn("movement", contradiction_axes)

    def test_bank_scenario_keeps_w4_as_outlier_and_avoids_false_pairs(self):
        report = analyze_case(
            {
                "w1": "خرج من البنك من الباب الرئيسي وكان يحمل حقيبة سوداء. ثم ركب سيارة حمراء.",
                "w2": "يخرج بسرعة من الباب الرئيسي ويحمل حقيبة. بعدها اتجه إلى سيارة كانت تنتظره.",
                "w3": "شاهدت رجلاً يخرج من البنك بسرعة ومعه حقيبة داكنة. وركب سيارة زرقاء كانت تنتظره خارج البنك.",
                "w4": "لم يخرج من البنك وكان بدون حقيبة. ثم دخل إلى البنك ولم يركب سيارة زرقاء.",
            }
        )
        self.assertEqual(report["outlier"]["witness_id"], "w4")
        pair_w2_w3 = [
            item for item in report["all_results"]
            if {item["witness_a"], item["witness_b"]} == {"w2", "w3"}
        ]
        self.assertFalse(any(item["final"]["verdict"] in {"contradiction", "possible_contradiction"} and item["axis"] == "vehicle" and "خارج البنك" in item["claim_b"]["original_text"] for item in pair_w2_w3))
        contradiction_text = " ".join(
            f"{item['claim_a']['original_text']} {item['claim_b']['original_text']}"
            for item in report["contradictions"]
        )
        self.assertIn("سيارة حمراء", contradiction_text)
        self.assertTrue("بدون حقيبة" in contradiction_text or "يحمل حقيبة" in contradiction_text)
        self.assertTrue("خرج" in contradiction_text or "دخل" in contradiction_text)


    def test_debug_shows_nli_blocked_for_filtered_cases(self):
        cases = [
            (
                {"w1": "كان يحمل حقيبة بنية.", "w2": "كان يحمل حقيبة داكنة."},
                {"agreement", "partial_agreement", "neutral", "sequence_support"},
            ),
            (
                {"w1": "خرج من البنك.", "w2": "ركب سيارة."},
                {"neutral", "sequence_support"},
            ),
            (
                {"w1": "كان داخل المطعم.", "w2": "كان في الشارع المقابل."},
                {"agreement", "partial_agreement", "neutral", "sequence_support"},
            ),
        ]
        for index, (witnesses, allowed_verdicts) in enumerate(cases, start=1):
            debug_path = os.path.join(OUTPUT_DIR, f"debug_case_test_{index}.json")
            try:
                report = analyze_case(witnesses, debug=True, debug_path=debug_path)
                self.assertTrue(os.path.exists(debug_path))
                with open(debug_path, encoding="utf-8") as file_obj:
                    debug_payload = json.load(file_obj)

                self.assertEqual(report["summary"]["nli_calls"], 0)
                self.assertIn("nli_filtered", report["summary"])
                self.assertIn("symbolic_decisions", report["summary"])
                self.assertEqual(verdict_count(report, "contradiction"), 0)

                for item in debug_payload["pair_decisions"]:
                    self.assertNotEqual(item["stage"], "nli")
                    self.assertIn(item["verdict"], allowed_verdicts)
                    self.assertNotEqual(item["verdict"], "contradiction")
            finally:
                if os.path.exists(debug_path):
                    os.remove(debug_path)

    def test_accident_scenario_uses_event_tags_and_marks_outlier(self):
        witnesses = {
            "w1": "السيارة صدمت الرجل عند الإشارة.",
            "w2": "رأيت السيارة تصدم الرجل بوضوح.",
            "w3": "وقع حادث والسيارة صدمت الرجل.",
            "w4": "لم أر أي سيارة تصدم أحدا. الرجل تعثر وسقط وحده. لم ينزل من السيارة.",
        }
        report = analyze_case(witnesses, debug=True, debug_path=os.path.join(OUTPUT_DIR, "debug_accident_case.json"))
        try:
            self.assertEqual(report["outlier"]["witness_id"], "w4")
            debug_pairs = json.load(open(report["debug_path"], encoding="utf-8"))["pair_decisions"]
            collision_unknown = [
                item for item in debug_pairs
                if item["verdict"] == "unknown_observation"
                and "collision" in {item["claim_a"].get("event_tag"), item["claim_b"].get("event_tag")}
            ]
            self.assertGreaterEqual(len(collision_unknown), 2)
            self.assertEqual(
                len([
                    item for item in report["contradictions"]
                    if "collision" in {item["claim_a"].get("event_tag"), item["claim_b"].get("event_tag")}
                ]),
                0,
            )
            with open(report["debug_path"], encoding="utf-8") as file_obj:
                debug_payload = json.load(file_obj)

            for pair in debug_payload["aligned_claim_pairs"]:
                claim_a = pair["claim_a"]
                claim_b = pair["claim_b"]
                texts = {claim_a["original_text"], claim_b["original_text"]}
                tags = {claim_a.get("event_tag"), claim_b.get("event_tag")}
                self.assertNotEqual(tags, {"collision", "vehicle"})
                self.assertFalse(
                    "لم ينزل من السيارة" in texts and any("صدمت" in text or "تصدم" in text for text in texts),
                    "vehicle-only claim must not align with collision claim",
                )

            final_pairs = [
                item for item in debug_payload["pair_decisions"]
                if {item["claim_a"]["original_text"], item["claim_b"]["original_text"]} & {"لم ينزل من السيارة"}
            ]
            self.assertEqual(final_pairs, [])
        finally:
            if report.get("debug_path") and os.path.exists(report["debug_path"]):
                os.remove(report["debug_path"])

    def test_driver_behavior_claims_are_extracted_but_not_compared_with_collision(self):
        witnesses = {
            "w1": "السيارة صدمت الرجل. السائق لم يتوقف. تابع طريقه. غادر بسرعة.",
            "w2": "السيارة صدمت الرجل. تباطأ قليلا. لم ينزل من السيارة.",
        }
        debug_path = os.path.join(OUTPUT_DIR, "debug_driver_behavior_case.json")
        try:
            report = analyze_case(witnesses, debug=True, debug_path=debug_path)
            with open(debug_path, encoding="utf-8") as file_obj:
                debug_payload = json.load(file_obj)

            extracted_w1 = debug_payload["extracted_claims"]["w1"]
            extracted_w2 = debug_payload["extracted_claims"]["w2"]
            values = {claim["value"] for claim in extracted_w1 + extracted_w2}
            expected_driver_values = {"did_not_stop", "continued_driving", "left_quickly", "slowed_down", "did_not_exit_vehicle"}
            self.assertIn("did_not_stop", values)
            self.assertIn("continued_driving", values)
            self.assertIn("left_quickly", values)
            self.assertIn("slowed_down", values)
            self.assertIn("did_not_exit_vehicle", values)
            self.assertTrue(
                all(
                    claim["event_tag"] == "driver_behavior"
                    for claim in extracted_w1 + extracted_w2
                    if claim["value"] in expected_driver_values
                )
            )

            for pair in debug_payload["aligned_claim_pairs"]:
                tags = {pair["claim_a"].get("event_tag"), pair["claim_b"].get("event_tag")}
                self.assertNotEqual(tags, {"collision", "driver_behavior"})
        finally:
            if os.path.exists(debug_path):
                os.remove(debug_path)

    def test_driver_behavior_stop_vs_no_stop_is_possible_contradiction(self):
        report = analyze_case(
            {
                "w1": "السائق لم يتوقف.",
                "w2": "السائق توقف قليلا.",
            }
        )
        possible = [item for item in report["possible"] if {item["claim_a"].get("event_tag"), item["claim_b"].get("event_tag")} == {"driver_behavior"}]
        self.assertGreaterEqual(len(possible), 1)
        self.assertEqual(verdict_count(report, "contradiction"), 0)
        self.assertTrue(all(item["claim_a"]["event_tag"] == "driver_behavior" for item in possible))
        self.assertTrue(all(item["claim_b"]["event_tag"] == "driver_behavior" for item in possible))

    def test_collision_and_driver_behavior_are_not_compared_as_contradiction(self):
        report = analyze_case(
            {
                "w1": "السيارة صدمت الرجل.",
                "w2": "السائق لم ينزل من السيارة.",
            },
            debug=True,
            debug_path=os.path.join(OUTPUT_DIR, "debug_collision_driver_behavior.json"),
        )
        try:
            self.assertEqual(verdict_count(report, "contradiction"), 0)
            self.assertEqual(verdict_count(report, "possible_contradiction"), 0)
            with open(report["debug_path"], encoding="utf-8") as file_obj:
                debug_payload = json.load(file_obj)
            self.assertEqual(debug_payload["aligned_claim_pairs"], [])
        finally:
            if report.get("debug_path") and os.path.exists(report["debug_path"]):
                os.remove(report["debug_path"])


    # ══════════════════════════════════════════════════════════════════════
    # Atomic-claim extraction tests
    # ══════════════════════════════════════════════════════════════════════

    def test_exit_without_payment_splits_into_two_claims(self):
        """حاول الخروج دون المرور على الصندوق → movement + payment, NOT one blended claim."""
        result = process_testimony("حاول الخروج دون المرور على الصندوق", "w1")
        relations = [c["relation"] for c in result["claims"]]
        # Must detect the payment negation separately
        self.assertIn("payment_status", relations)
        # Split segments must be at least 2
        self.assertGreaterEqual(len(result["split_segments"]), 2)

    def test_exit_without_payment_movement_polarity_is_positive(self):
        """After splitting دون المرور, the movement claim must stay positive."""
        result = process_testimony("اتجه نحو الباب دون الدفع", "w1")
        movement_claims = [c for c in result["claims"] if c.get("event_tag") == "movement"]
        self.assertTrue(
            any(c["polarity"] == "positive" for c in movement_claims),
            f"No positive movement claim found. Claims: {[(c['relation'], c['polarity']) for c in result['claims']]}",
        )

    def test_carries_phone_and_moves_does_not_create_false_contradiction(self):
        """يحمل الهاتف ويتجه نحو الباب — no false contradiction with يحاول الخروج."""
        report = analyze_case({
            "w1": "يحمل الهاتف ويتجه نحو الباب",
            "w2": "يحاول الخروج",
        })
        # object event_tag must not be aligned against movement event_tag
        cross_pairs = [
            r for r in report.get("all_results", [])
            if {r["claim_a"].get("event_tag"), r["claim_b"].get("event_tag")} == {"object", "movement"}
        ]
        self.assertEqual(cross_pairs, [], "object vs movement claims must never be aligned")

    def test_movement_not_falsely_contradicted_when_dunno_targets_payment(self):
        """خرج دون الدفع (w1) vs خرج (w2) → agreement on movement, not contradiction."""
        report = analyze_case({
            "w1": "خرج دون الدفع",
            "w2": "خرج من المتجر",
        })
        movement_contradictions = [
            r for r in report.get("contradictions", [])
            if r["claim_a"].get("event_tag") == "movement"
            and r["claim_b"].get("event_tag") == "movement"
        ]
        self.assertEqual(
            movement_contradictions,
            [],
            "Movement claims must agree when only payment differs",
        )

    def test_concealment_vs_payment_are_separate_and_compared_correctly(self):
        """لم يخف شيئاً وكان متجهاً للصندوق → concealment + payment, no cross-blending."""
        result = process_testimony("لم يخف شيئا وكان متجها للصندوق", "w1")
        relations = [c["relation"] for c in result["claims"]]
        self.assertIn("concealment", relations)
        self.assertIn("payment_context", relations)
        concealment_claims = [c for c in result["claims"] if c["relation"] == "concealment"]
        self.assertTrue(any(c["polarity"] == "negative" for c in concealment_claims))
        payment_claims = [c for c in result["claims"] if c["relation"] == "payment_context"]
        self.assertTrue(any(c["polarity"] == "positive" for c in payment_claims))

    def test_validate_atomic_claim_returns_required_fields(self):
        """validate_atomic_claim must return valid, issues, event_tag, relation, polarity, value."""
        from src.claim_extractor import validate_atomic_claim
        result = process_testimony("دفع ثمن البضاعة", "w1")
        for claim in result["claims"]:
            v = validate_atomic_claim(claim)
            for key in ("valid", "issues", "event_tag", "relation", "polarity", "value"):
                self.assertIn(key, v)
            self.assertIsInstance(v["valid"], bool)
            self.assertIsInstance(v["issues"], list)

    def test_process_testimony_includes_debug_fields(self):
        """process_testimony must expose split_segments, atomic_validation, flagged_claims."""
        result = process_testimony("خرج من المتجر بسرعة", "w1")
        self.assertIn("split_segments", result)
        self.assertIn("atomic_validation", result)
        self.assertIn("flagged_claims", result)
        self.assertIsInstance(result["split_segments"], list)
        self.assertGreaterEqual(len(result["split_segments"]), 1)

    def test_movement_polarity_positive_when_no_direct_negation(self):
        """Any movement verb without direct negation must produce polarity=positive."""
        cases = [
            "خرج من المحل",
            "دخل من الباب الرئيسي",
            "اتجه نحو الباب",
            "ركض بسرعة",
            "مشى بهدوء",
        ]
        for testimony in cases:
            result = process_testimony(testimony, "w1")
            movement_claims = [c for c in result["claims"] if c.get("event_tag") == "movement"]
            if movement_claims:
                self.assertTrue(
                    any(c["polarity"] == "positive" for c in movement_claims),
                    f"Expected positive movement in: '{testimony}'",
                )

    def test_movement_polarity_negative_when_directly_negated(self):
        """لم يخرج / لم يدخل must produce polarity=negative on the movement claim."""
        cases = [
            ("لم يخرج من المتجر", "movement_state"),
            ("لم يدخل من الباب الخلفي", "movement_state"),
        ]
        for testimony, expected_relation in cases:
            result = process_testimony(testimony, "w1")
            matching = [c for c in result["claims"] if c.get("relation") == expected_relation]
            if matching:
                self.assertTrue(
                    any(c["polarity"] == "negative" for c in matching),
                    f"Expected negative polarity in: '{testimony}'",
                )

    def test_payment_axis_never_aligns_with_movement_axis(self):
        """payment and movement claims from different witnesses must never be paired."""
        report = analyze_case({
            "w1": "دفع ثمن البضاعة",
            "w2": "خرج من المتجر",
        })
        cross_pairs = [
            r for r in report.get("all_results", [])
            if {r["claim_a"].get("axis"), r["claim_b"].get("axis")} == {"payment", "movement"}
        ]
        self.assertEqual(cross_pairs, [], "payment axis must never align with movement axis")

    def test_theft_scenario_atomic_output(self):
        """Full theft scenario: claims are atomic, polarity scoped, no false pairs."""
        witnesses = {
            "w1": "أخذ علبة وأخفاها في جيبه ثم اتجه نحو الباب دون أن يدفع.",
            "w2": "حمل غرضا ووضعه في جيبه ثم خرج دون الدفع.",
            "w3": "لم يخف شيئا وكان متجها للصندوق ولم تكن هناك محاولة سرقة.",
        }
        report = analyze_case(witnesses)
        # w3 should be the outlier
        self.assertEqual(report["outlier"]["witness_id"], "w3")
        axes = {r["axis"] for r in report.get("contradictions", [])}
        self.assertFalse({"movement", "payment"} & axes, f"Did not expect movement/payment contradictions, got: {axes}")
        # No movement vs payment false contradiction
        cross = [
            r for r in report.get("contradictions", [])
            if {r["claim_a"].get("event_tag"), r["claim_b"].get("event_tag")} == {"movement", "payment"}
        ]
        self.assertEqual(cross, [])

    def test_movement_scenario_no_false_contradiction_between_witnesses(self):
        """Two witnesses describing the same exit should agree, not contradict."""
        report = analyze_case({
            "w1": "خرج من المتجر بسرعة دون الدفع.",
            "w2": "غادر المحل بسرعة.",
        })
        movement_contradictions = [
            r for r in report.get("contradictions", [])
            if r["claim_a"].get("event_tag") == "movement"
            and r["claim_b"].get("event_tag") == "movement"
        ]
        self.assertEqual(movement_contradictions, [], "Same exit described by both witnesses must not contradict")


if __name__ == "__main__":
    unittest.main()
