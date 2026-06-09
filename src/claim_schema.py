"""
General attribute-based claim schema for Arabic witness testimony analysis.

Architecture
────────────
Each claim is enriched with three new fields:
  entity           — WHAT the claim is about  (suspect, item, payment, …)
  attribute        — WHAT property is asserted (concealment, payment_status, destination, …)
  normalized_value — canonical value string    (hidden, paid, cashier, pocket, …)

The general comparator (compare_attributes) uses only:
  - entity compatibility
  - attribute equality
  - normalized_value + EXCLUSIVE_VALUE_PAIRS
  - polarity + modality/intent flag

No hardcoded per-scenario rules.  New contradiction types are handled
automatically as long as the correct attribute/value is assigned.
"""

from __future__ import annotations

from typing import Any


# ══════════════════════════════════════════════════════════════════════════════
# 1 — Relation → (attribute, entity) mapping
# ══════════════════════════════════════════════════════════════════════════════

RELATION_TO_ATTR_ENTITY: dict[str, tuple[str, str]] = {
    "concealment":       ("concealment",        "item"),
    "payment_status":    ("payment_status",     "payment"),
    "payment_context":   ("destination",        "suspect"),
    "movement_target":   ("destination",        "suspect"),
    "movement_state":    ("movement_direction", "suspect"),
    "speed":             ("movement_pace",      "suspect"),
    "object_presence":   ("object_presence",    "item"),
    "object_action":     ("object_action",      "item"),
    "theft_attempt":     ("theft_attempt",      "event"),
    "intent":            ("intent",             "suspect"),
    "collision":         ("collision",          "event"),
    "fall":              ("fall",               "event"),
    "driver_behavior":   ("driver_behavior",    "driver"),
    "vehicle":           ("vehicle_presence",   "vehicle"),
    "clothing":          ("appearance",         "suspect"),
    "appearance_height": ("appearance_height",  "suspect"),
    "appearance_color":  ("appearance_color",   "suspect"),
    "location":          ("location",           "suspect"),
    "time":              ("temporal",           "event"),
    "employee_action":   ("employee_action",    "employee"),
}

# ══════════════════════════════════════════════════════════════════════════════
# 2 — Entity compatibility
# ══════════════════════════════════════════════════════════════════════════════

ENTITY_COMPATIBILITY: dict[str, set[str]] = {
    "suspect": {"suspect", "person"},
    "item":    {"item", "object"},
    "payment": {"payment"},
    "vehicle": {"vehicle"},
    "employee":{"employee"},
    "event":   {"event"},
    "driver":  {"driver", "suspect"},
}

# ══════════════════════════════════════════════════════════════════════════════
# 3 — Value normalization maps
#     attribute → { canonical_value: [raw_values_and_arabic_phrases] }
#
#     These are CONCEPT GROUPS.  No hardcoded per-scenario rules — just
#     surface forms that map to a canonical bucket.
# ══════════════════════════════════════════════════════════════════════════════

ATTRIBUTE_VALUE_MAPS: dict[str, dict[str, list[str]]] = {

    "concealment": {
        "hidden":  [
            "hidden_in_pocket", "pocket",
            "في جيبه", "في جيب", "بجيبه", "في الجيب", "الجيب",
            "أخفى", "اخفى", "وضعه في جيبه", "وضعها في جيبه",
            "أدخله في جيبه", "ادخله في جيبه",
        ],
        "visible": [
            "not_hidden",
            "بيده", "في يده", "بيديه", "يحمل بيده",
            "بشكل واضح", "بشكل مكشوف",
        ],
    },

    "payment_status": {
        "paid":   ["paid",   "دفع", "سدد", "قام بالدفع", "دفع الثمن"],
        "unpaid": ["unpaid", "لم يدفع", "دون دفع", "بدون دفع", "ما دفع"],
    },

    "destination": {
        "cashier": [
            "to_register",
            "الصندوق", "للصندوق", "بالصندوق",
            "الكاشير", "للكاشير",
            "المحاسبة", "المحاسب",
        ],
        "exit": [
            "to_exit", "left_scene", "attempted_exit",
            "الباب", "للباب", "نحو الباب",
            "المخرج", "الخروج", "نحو المخرج",
        ],
        "alley":       ["toward_alley",       "الزقاق", "زقاق", "الحارة"],
        "main_street": ["toward_main_street",  "الشارع الرئيسي", "الشارع الكبير"],
    },

    "movement_direction": {
        "enter": ["entered_scene", "entered_back_door", "دخل", "دخلت"],
        "exit":  ["left_scene",    "left_back_door",    "خرج", "غادر", "هرب"],
        "run":   ["ran",   "ركض"],
        "walk":  ["walked", "مشى", "سار"],
    },

    "object_presence": {
        "with_item":    ["box", "with_bag", "with_item", "حقيبة", "صندوق"],
        "without_item": ["without_box", "without_bag", "without_item"],
    },

    "object_location": {
        "pocket": [
            "pocket", "hidden_in_pocket",
            "في جيبه", "في جيب", "بجيبه", "في الجيب", "الجيب",
            "داخل الجيب",
        ],
        "hand": [
            "hand", "visible",
            "بيده", "في يده", "بيديه", "يحمل بيده",
            "في يد", "ممسك",
        ],
        "bag": [
            "bag", "with_bag",
            "في الحقيبة", "بالحقيبة", "داخل الحقيبة",
        ],
        "shelf": ["shelf", "على الرف", "الرف", "على الطاولة"],
    },

    "movement_pace": {
        "fast": ["بسرعة", "سريعا", "مسرعا", "سريعًا", "مسرعًا"],
        "slow": ["ببطء", "بهدوء", "بهدوءٍ", "ببطء شديد"],
    },

    "appearance_height": {
        "tall":   ["طويل", "طويلة"],
        "short":  ["قصير", "قصيرة"],
        "medium": ["متوسط", "متوسطة"],
    },

    "driver_behavior": {
        "stopped":           ["stopped",           "توقف"],
        "did_not_stop":      ["did_not_stop",      "لم يتوقف"],
        "slowed_down":       ["slowed_down",       "تباطأ", "خفف السرعة"],
        "continued_driving": ["continued_driving", "تابع طريقه", "واصل السير"],
        "left_quickly":      ["left_quickly",      "غادر بسرعة", "هرب بالسيارة"],
        "exited_vehicle":    ["exited_vehicle",    "نزل من السيارة", "خرج من السيارة"],
        "did_not_exit":      ["did_not_exit_vehicle", "لم ينزل", "لم يخرج من السيارة"],
    },

    "location": {
        "north": ["الشمالي", "شمال", "الباب الشمالي", "من الشمال"],
        "south": ["الجنوبي", "جنوب", "الباب الجنوبي", "من الجنوب"],
        "east":  ["الشرقي",  "شرق",  "الباب الشرقي",  "من الشرق"],
        "west":  ["الغربي",  "غرب",  "الباب الغربي",  "من الغرب"],
        "front": ["الامامي", "الأمامي", "الباب الأمامي", "الباب الامامي", "أمام", "امام"],
        "back":  ["الخلفي",  "الباب الخلفي", "خلف"],
    },
}

# ══════════════════════════════════════════════════════════════════════════════
# 4 — Mutually exclusive value pairs
#
#     HARD pairs → "contradiction":  the two values are logically incompatible
#       and cannot both be true at the same moment (paid vs unpaid, etc.).
#
#     SOFT pairs → "possible_contradiction":  the values are incompatible at a
#       single snapshot but can differ due to temporal sequence, point-of-view,
#       or state change (pocket vs hand, exit vs cashier).
#
#     movement_direction enter/exit is NOT listed here — the symbolic layer
#     already handles enter/exit via _is_sequence_compatible and subtype checks.
# ══════════════════════════════════════════════════════════════════════════════

EXCLUSIVE_VALUE_PAIRS_HARD: dict[str, list[tuple[str, str]]] = {
    "concealment":       [("hidden", "visible")],
    "payment_status":    [("paid", "unpaid")],
    "object_presence":   [("with_item", "without_item")],
    "appearance_height": [("tall", "short")],
    # Same person cannot head to two different destinations simultaneously
    "destination":       [("exit", "cashier"), ("alley", "main_street")],
    "location":          [("north", "south"), ("east", "west"), ("front", "back")],
}

EXCLUSIVE_VALUE_PAIRS_SOFT: dict[str, list[tuple[str, str]]] = {
    # object_location is SOFT: the same item can be in pocket at T1 and hand at T2
    "object_location": [
        ("pocket", "hand"), ("pocket", "bag"),
        ("pocket", "shelf"), ("hand", "bag"), ("hand", "shelf"),
    ],
    "movement_pace":   [("fast", "slow")],
    "driver_behavior": [
        ("stopped", "did_not_stop"),
        ("exited_vehicle", "did_not_exit"),
        ("continued_driving", "stopped"),
    ],
}

# Backward-compatible alias used by external code that imports EXCLUSIVE_VALUE_PAIRS
EXCLUSIVE_VALUE_PAIRS: dict[str, list[tuple[str, str]]] = {
    **EXCLUSIVE_VALUE_PAIRS_HARD,
    **EXCLUSIVE_VALUE_PAIRS_SOFT,
}

# ══════════════════════════════════════════════════════════════════════════════
# 4b — Consensus attribute tiers
#
#     Govern the multi-witness consensus/outlier engine.  Independent of the
#     pairwise comparator — a claim can be in a HARD tier here without also
#     being in EXCLUSIVE_VALUE_PAIRS (e.g. "collision").
#
#     HARD  (tier_weight = 1.0) — logical impossibility to hold two values
#       at once; minority deviation is a strong signal.
#     SOFT  (tier_weight = 0.4) — state can differ by time or perspective;
#       minority deviation is a weak signal.
#     Anything not listed in either set is left to the symbolic layer.
# ══════════════════════════════════════════════════════════════════════════════

HARD_CONSENSUS_ATTRIBUTES: frozenset[str] = frozenset({
    "payment_status",
    "concealment",
    "object_presence",
    "collision",
    "appearance_height",
})

SOFT_CONSENSUS_ATTRIBUTES: frozenset[str] = frozenset({
    "object_location",
    "destination",
    "movement_pace",
    "driver_behavior",
})

# tier_weight lookup used by the consensus engine
CONSENSUS_TIER_WEIGHTS: dict[str, float] = {
    **{attr: 1.0 for attr in HARD_CONSENSUS_ATTRIBUTES},
    **{attr: 0.4 for attr in SOFT_CONSENSUS_ATTRIBUTES},
}

# Attributes whose comparison logic is too nuanced for the general attribute comparator
# (observation_negation, subtypes, sequence compatibility, color groups, time buckets, etc.).
# Claims with these attributes are returned as neutral so the symbolic layer handles them.
# Attribute names that are semantically equivalent to "object_presence".
# Any claim whose attribute is in this set is treated as an object_presence claim.
OBJECT_PRESENCE_ATTRIBUTE_ALIASES: frozenset[str] = frozenset({
    "object_presence", "object", "weapon", "tool", "item_presence",
})

SYMBOLIC_ONLY_ATTRIBUTES: frozenset[str] = frozenset({
    "movement_direction",  # subtype / observation_negation / sequence logic in symbolic rules
    "temporal",            # time-bucket matching
    "location",            # north/south and inside/outside opposites
    "vehicle_presence",    # color-group matching
    "appearance",          # color-group matching
    "employee_action",
    "intent",
    "theft_attempt",
    "collision",
    "fall",
    "object_action",       # polarity + generic-object matching in symbolic rules
})

# Relations whose claims represent intent/movement-toward rather than a confirmed fact.
# Contradictions involving these are downgraded to possible_contradiction.
INTENT_RELATIONS: frozenset[str] = frozenset({
    "intent", "payment_context",
})

INTENT_MODALITIES: frozenset[str] = frozenset({
    "inferred", "opinion", "hearsay",
})

# ══════════════════════════════════════════════════════════════════════════════
# 5 — Internal helpers
# ══════════════════════════════════════════════════════════════════════════════

def _normalize_value(attribute: str, raw_value: str, text: str = "") -> str:
    """
    Map a raw claim value (or Arabic phrase in text) to a canonical value bucket.
    Falls back to the raw value if no match is found.

    Two-pass strategy:
      Pass 1 — exact match against raw_value (prevents "paid" matching inside "unpaid").
      Pass 2 — substring match against combined (raw_value + text).
    """
    value_map = ATTRIBUTE_VALUE_MAPS.get(attribute, {})
    raw_lower = raw_value.lower().strip()
    combined  = (raw_lower + " " + text.lower()).strip()

    # Pass 1: exact match on the raw value
    for canonical, matchers in value_map.items():
        for matcher in matchers:
            if matcher.lower() == raw_lower:
                return canonical

    # Pass 2: substring match (longer matchers checked first to avoid prefix traps)
    for canonical, matchers in value_map.items():
        for matcher in sorted(matchers, key=len, reverse=True):
            if matcher.lower() in combined:
                return canonical

    # Generic fallback for object_presence: any *_present / *_absent suffix
    if attribute == "object_presence":
        if raw_lower.endswith("_present"):
            return "with_item"
        if raw_lower.endswith("_absent"):
            return "without_item"

    return raw_lower


def _extract_object_location_from_text(text: str) -> str | None:
    """Detect object_location canonical value from raw claim text."""
    value_map = ATTRIBUTE_VALUE_MAPS.get("object_location", {})
    text_lower = text.lower()
    for canonical, matchers in value_map.items():
        for matcher in matchers:
            if matcher in text_lower:
                return canonical
    return None


def _entities_compatible(entity_a: str, entity_b: str) -> bool:
    compat_a = ENTITY_COMPATIBILITY.get(entity_a, {entity_a})
    compat_b = ENTITY_COMPATIBILITY.get(entity_b, {entity_b})
    return bool(compat_a & compat_b)


def _claim_signal_strength(claim: dict[str, Any]) -> float:
    certainty = {"high": 1.0, "medium": 0.7, "low": 0.4}.get(
        claim.get("certainty", "medium"), 0.7
    )
    modality = {"observed": 1.0, "unknown": 0.8, "inferred": 0.6,
                "opinion": 0.35, "hearsay": 0.3}.get(
        claim.get("modality", "unknown"), 0.75
    )
    return round(certainty * modality * claim.get("confidence", 0.7), 3)


def _is_intent_claim(claim: dict[str, Any]) -> bool:
    """
    Return True if the claim expresses intent or movement-toward rather than a
    confirmed completed fact.  Contradictions with intent claims are weaker.
    """
    return (
        claim.get("modality") in INTENT_MODALITIES
        or claim.get("relation") in INTENT_RELATIONS
    )


# ══════════════════════════════════════════════════════════════════════════════
# 6 — Public API
# ══════════════════════════════════════════════════════════════════════════════

def enrich_claim(claim: dict[str, Any]) -> dict[str, Any]:
    """
    Add entity, attribute, and normalized_value to a claim dict in-place.

    Priority:
    1. Map relation → (attribute, entity) via RELATION_TO_ATTR_ENTITY
    2. For concealment / object_action / general_action, detect object_location
       from claim text as a richer attribute when available.
    """
    relation = claim.get("relation", "general_action")
    attr, entity = RELATION_TO_ATTR_ENTITY.get(relation, (None, "suspect"))

    claim["entity"] = entity
    claim["attribute"] = attr
    claim["normalized_value"] = None

    if attr:
        raw_value = str(claim.get("value", ""))
        text = claim.get("normalized_text", "")
        claim["normalized_value"] = _normalize_value(attr, raw_value, text)

    # For concealment claims, also check if the text reveals object_location
    # (e.g. "أخفاه في جيبه" → concealment:hidden AND object_location:pocket)
    text_for_loc = claim.get("normalized_text", "")
    if relation in {"concealment", "object_action"} or attr is None:
        obj_loc = _extract_object_location_from_text(text_for_loc)
        if obj_loc:
            # Always promote to object_location when a specific location is detectable.
            # The existing symbolic rules use *relation* (not *attribute*), so the
            # concealment-vs-concealment comparisons remain unaffected.
            claim["attribute"] = "object_location"
            claim["normalized_value"] = obj_loc
            claim["entity"] = "item"

    return claim


def compare_attributes(
    claim_a: dict[str, Any],
    claim_b: dict[str, Any],
) -> tuple[str, float, list[str], str]:
    """
    General structural comparator.

    Algorithm (no hardcoded scenario rules):
      1. Both claims must share the same attribute; otherwise neutral.
      2. Entities must be compatible; otherwise neutral.
      3. Same normalized_value + same polarity       → agreement
      4. Same normalized_value + different polarity  → contradiction
      5. Values in EXCLUSIVE_VALUE_PAIRS             → contradiction (or possible if intent)
      6. Non-exclusive different values              → possible_contradiction
      7. Modality/intent flag always downgrade contradiction → possible_contradiction

    Returns (verdict, base_score, reasons, "attribute").
    The caller is responsible for applying _score_from_claims().
    """
    attr_a = claim_a.get("attribute")
    attr_b = claim_b.get("attribute")
    reasons: list[str] = []

    if not attr_a or not attr_b:
        return "neutral", 0.0, ["missing attribute on one or both claims"], "attribute"

    # Treat object-related attribute aliases as "object_presence" so that, e.g.,
    # a claim with attribute="weapon" is compared against one with attribute="object_presence".
    if attr_a in OBJECT_PRESENCE_ATTRIBUTE_ALIASES and attr_b in OBJECT_PRESENCE_ATTRIBUTE_ALIASES:
        attr_a = attr_b = "object_presence"

    if attr_a != attr_b:
        return "neutral", 0.0, [f"different attributes: {attr_a} vs {attr_b}"], "attribute"

    if attr_a in SYMBOLIC_ONLY_ATTRIBUTES:
        return "neutral", 0.0, [f"attribute '{attr_a}' is handled by symbolic rules"], "attribute"

    entity_a = claim_a.get("entity", "suspect")
    entity_b = claim_b.get("entity", "suspect")
    if not _entities_compatible(entity_a, entity_b):
        return "neutral", 0.0, [f"incompatible entities: {entity_a} vs {entity_b}"], "attribute"

    norm_a = claim_a.get("normalized_value")
    norm_b = claim_b.get("normalized_value")
    pol_a  = claim_a.get("polarity", "positive")
    pol_b  = claim_b.get("polarity", "positive")

    # For object_presence: a named specific object (e.g. "knife", "tool") implies
    # the object is present.  Resolve raw/unrecognised values to "with_item" so
    # that "knife vs tool" → agreement and "knife vs without_item" → contradiction
    # via the existing EXCLUSIVE_VALUE_PAIRS_HARD logic.
    if attr_a == "object_presence":
        canonical_keys = set(ATTRIBUTE_VALUE_MAPS["object_presence"].keys())
        _absence_markers = ("without", "no_", "not_", "no ", "not ", "لا ", "لم ", "بدون", "ليس")
        if norm_a and norm_a not in canonical_keys:
            norm_a = "without_item" if any(m in norm_a for m in _absence_markers) else "with_item"
        if norm_b and norm_b not in canonical_keys:
            norm_b = "without_item" if any(m in norm_b for m in _absence_markers) else "with_item"

    strength = min(_claim_signal_strength(claim_a), _claim_signal_strength(claim_b))
    is_intent = _is_intent_claim(claim_a) or _is_intent_claim(claim_b)

    # ── Case A: Same canonical value ──────────────────────────────────────────
    if norm_a and norm_b and norm_a == norm_b:
        if pol_a == pol_b:
            reasons.append(
                f"Attribute '{attr_a}': same value '{norm_a}' and same polarity — agreement."
            )
            return "agreement", round(min(1.0, strength * 1.1), 3), reasons, "attribute"

        # Same value, opposite polarity (e.g. both about "payment:paid" but one affirms, one denies)
        reasons.append(
            f"Attribute '{attr_a}': same value '{norm_a}', opposite polarity ({pol_a} vs {pol_b})."
        )
        score = round(min(1.0, strength * 1.3), 3)
        if is_intent:
            reasons.append("At least one claim expresses intent/inference — downgraded to possible.")
            return "possible_contradiction", round(score * 0.7, 3), reasons, "attribute"
        return "contradiction", score, reasons, "attribute"

    # ── Case B: Mutually exclusive values ─────────────────────────────────────
    for (v1, v2) in EXCLUSIVE_VALUE_PAIRS_HARD.get(attr_a, []):
        if (norm_a == v1 and norm_b == v2) or (norm_a == v2 and norm_b == v1):
            reasons.append(
                f"Attribute '{attr_a}': hard-exclusive values '{norm_a}' vs '{norm_b}'."
            )
            score = round(min(1.0, strength * 1.2), 3)
            if is_intent:
                reasons.append("At least one claim expresses intent/inference — downgraded to possible.")
                return "possible_contradiction", round(score * 0.7, 3), reasons, "attribute"
            return "contradiction", score, reasons, "attribute"

    for (v1, v2) in EXCLUSIVE_VALUE_PAIRS_SOFT.get(attr_a, []):
        if (norm_a == v1 and norm_b == v2) or (norm_a == v2 and norm_b == v1):
            reasons.append(
                f"Attribute '{attr_a}': soft-exclusive values '{norm_a}' vs '{norm_b}' "
                f"(state may differ over time)."
            )
            score = round(min(1.0, strength * 1.1), 3)
            if is_intent:
                reasons.append("At least one claim expresses intent/inference — downgraded to possible.")
            return "possible_contradiction", round(score * 0.7 if is_intent else score, 3), reasons, "attribute"

    # ── Case C: Different non-exclusive values ────────────────────────────────
    # Only fire when the attribute has a known value map (canonical buckets exist).
    # Attributes without a map (temporal, location, vehicle_presence, appearance, …)
    # return neutral so the symbolic layer can handle them with domain-specific rules.
    has_value_map = attr_a in ATTRIBUTE_VALUE_MAPS
    if has_value_map and norm_a and norm_b and norm_a != norm_b:
        if pol_a == pol_b:
            reasons.append(
                f"Attribute '{attr_a}': different non-exclusive values '{norm_a}' vs '{norm_b}' "
                f"with same polarity — state mismatch."
            )
            return "possible_contradiction", round(strength * 0.55, 3), reasons, "attribute"

        reasons.append(
            f"Attribute '{attr_a}': values '{norm_a}' ({pol_a}) vs '{norm_b}' ({pol_b}) differ."
        )
        return "possible_contradiction", round(strength * 0.5, 3), reasons, "attribute"

    return "neutral", 0.0, ["values could not be normalized or compared"], "attribute"
