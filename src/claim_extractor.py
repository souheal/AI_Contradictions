"""Claim extraction for Arabic multi-witness analysis."""

from __future__ import annotations

import re
from typing import Any

from src.claim_schema import enrich_claim


ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
PUNCT_RE = re.compile(r"[،؛:!\?\.\n]+")
NEGATION_RE = re.compile(r"\b(لم|لن|ليس|ما|لا|بدون|دون)\b")

# Checks if a movement verb is DIRECTLY negated (لم يخرج, ما دخل, …)
# Used to scope polarity to the movement relation only.
MOVEMENT_LOCAL_NEGATION_RE = re.compile(
    r"(لم|لن|ما|لا)\s+"
    r"(يخرج|خرج|يغادر|غادر|يهرب|هرب|يدخل|دخل|دخلت|"
    r"يتجه|اتجه|يتوجه|توجه|يذهب|ذهب|يركض|ركض|"
    r"يمشي|مشى|يسير|سار)"
)

LOW_CERTAINTY_MARKERS = (
    "ربما",
    "ممكن",
    "يمكن",
    "قد يكون",
    "على الاغلب",
    "على الأغلب",
    "يبدو",
    "يبدو انه",
    "يبدو أنه",
    "لا اعلم",
    "لا أعلم",
    "لست متأكد",
    "لست متاكد",
)
OPINION_MARKERS = ("أعتقد", "اعتقد", "أظن", "اظن", "برأيي", "برايي")
HEARSAY_MARKERS = ("قالوا", "قيل", "سمعت أن", "سمعت ان", "أخبرني", "اخبرني")
OBSERVATION_MARKERS = ("رأيت", "رايت", "شاهدت", "لاحظت", "شفت")

SUBJECT_PATTERNS = {
    "employee": ("الموظف", "البائع", "الحارس", "الكاشير"),
    "victim": ("الضحية", "المجني", "المصاب"),
    "witness": ("أنا", "انا", "كنت", "برأيي", "برايي"),
}

OBJECT_WORDS = ("حقيبة", "شنطة", "علبة", "غرض", "شيء", "محفظة", "هاتف", "كيس", "صندوق")
SPEED_WORDS = {"بسرعة", "سريعا", "سريعًا", "ببطء", "بهدوء", "مسرعا", "مسرعًا"}
HEIGHT_WORDS = {"طويل", "قصير", "متوسط"}
COLOR_WORDS = {"أسود", "اسود", "أبيض", "ابيض", "داكن", "غامق", "فاتح", "أزرق", "ازرق", "أحمر", "احمر", "رمادي", "بني", "أخضر", "اخضر", "أصفر", "اصفر", "بنفسجي"}
LOCATION_WORDS = {"داخل", "خارج", "أمام", "امام", "خلف", "عند", "بجانب", "في", "شمال", "جنوب"}

RELATION_GROUPS = {
    "collision": "action",
    "fall": "action",
    "driver_behavior": "driver_behavior",
    "appearance_height": "appearance",
    "appearance_color": "appearance",
    "clothing": "clothing",
    "time": "time",
    "location": "location",
    "movement_target": "movement",
    "movement_state": "movement",
    "speed": "movement",
    "vehicle": "vehicle",
    "payment_status": "payment",
    "payment_context": "payment",
    "concealment": "object",
    "object_presence": "object",
    "object_action": "action",
    "employee_action": "employee_response",
    "theft_attempt": "theft_attempt",
    "intent": "intent",
    "general_action": "action",
}

TIME_RE = re.compile(
    r"(?:الساعة\s+\d{1,2}(?::\d{1,2})?|حوالي\s+\d{1,2}|\d{1,2}(?::\d{1,2})?\s*(?:صباحا|مساء|ليلا)?|"
    r"التاسعة|العاشرة|الحادية عشرة|الثامنة|السابعة|الصباح|المساء|الليل)"
)
LOCATION_RE = re.compile(
    r"(داخل\s+\S+|خارج\s+\S+|أمام\s+\S+|امام\s+\S+|خلف\s+\S+|عند\s+\S+|بجانب\s+\S+|في\s+\S+|شمال\s+\S+|جنوب\s+\S+|"
    r"من\s+الباب\s+\S+|الباب\s+\S+|الشمالي|الجنوبي|الشرقي|الغربي|الامامي|الأمامي|الخلفي)"
)
VEHICLE_RE = re.compile(r"(سيارة(?:\s+\S+){0,3}|مركبة(?:\s+\S+){0,3})")
OBSERVATION_NEGATION_RE = re.compile(
    r"(لم\s+أر(?:ه|ها|هم)?|لم\s+أشاهد|لم\s+ألاحظ"
    r"|لم\s+ار(?:ه|ها|هم)?|لم\s+اشاهد|لم\s+الاحظ"
    r"|ما\s+شفت)"
)

# Checks if a movement verb is DIRECTLY negated (لم يخرج, ما دخل, …)
# Used to scope polarity to the movement relation only.
MOVEMENT_LOCAL_NEGATION_RE = re.compile(
    r"(لم|لن|ما|لا)\s+"
    r"(يخرج|خرج|يغادر|غادر|يهرب|هرب|يدخل|دخل|دخلت|"
    r"يتجه|اتجه|يتوجه|توجه|يذهب|ذهب|يركض|ركض|"
    r"يمشي|مشى|يسير|سار)"
)
BACK_DOOR_RE = re.compile(r"(الباب الخلفي)")

# ── Arrival-after-event: witness arrived after the incident ────────────────
ARRIVAL_AFTER_EVENT_RE = re.compile(
    r"(?:وصل|وصلت|جيت|جئت|جاء|حضرت|حضر|دخل|دخلت|اتيت|اتى)\s+"
    r"(?:"
    r"بعد\s+(?:دقايق|دقائق|لحظات|دقيقة|فترة|وقت|قليل|الحادث|الواقعة|الحادثة|ما\s+حدث)"
    r"|لاحقا|لاحقاً"
    r")"
)

# ── Uncertainty / limited-observation markers ──────────────────────────────
# Include both normalized (أ→ا, diacritics stripped) and original forms.
UNCERTAINTY_MARKERS = (
    "لا استطيع الجزم",
    "لا أستطيع الجزم",
    "لم اتمكن من التاكد",
    "لم أتمكن من التأكد",
    "لا اعلم ان كان",
    "لا أعلم إن كان",
    "لا اعرف ان كان",
    "لا أعرف إن كان",
    "لم ار بوضوح",
    "لم أرَ بوضوح",
    "لم الاحظ بوضوح",
    "لم ألاحظ بوضوح",
    "لم اشاهد بوضوح",
    "لم أشاهد بوضوح",
    "غير متاكد",
    "غير متأكد",
    "لم اتاكد",
    "لم أتأكد",
    "لم استطع التاكد",
    "لم أستطع التأكد",
)

# ── Weapon / tool detection ────────────────────────────────────────────────
WEAPON_WORDS = ("سكين", "سلاح", "مسدس", "بندقية", "خنجر")
# "اداة" is normalized form of "أداة"; included because "يمسك الأداة" is a weapon claim
WEAPON_OR_TOOL_WORDS = WEAPON_WORDS + ("اداة", "أداة")
WEAPON_SHARP_PHRASES = (
    "شيء حاد",
    "شيئا حادا",   # original form
    "شيئًا حادًا",
    "شييا حادا",   # normalized: ئ→ي, diacritics stripped
    "اداة حادة",   # normalized أداة
    "أداة حادة",
)

WEAPON_HOLD_TRIGGERS = (
    "يحمل", "يمسك", "يرفع", "يشهر", "اشهر", "أشهر",
    "اخرج", "أخرج", "يخفي", "اخفي", "يمتلك", "معه", "بيده",
)

WEAPON_ABSENCE_TRIGGERS = (
    "لم ار",
    "لم أر",
    "لم الاحظ",
    "لم ألاحظ",
    "لم اشاهد",
    "لم أشاهد",
    "ما شفت",
    "لا يوجد",
    "ليس هناك",
    "لم يكن هناك",
    "لم يكن ثمة",
)

EVENT_TAG_BY_RELATION = {
    "collision": "collision",
    "fall": "fall",
    "driver_behavior": "driver_behavior",
    "movement_target": "movement",
    "movement_state": "movement",
    "speed": "movement",
    "vehicle": "vehicle",
    "object_presence": "object",
    "object_action": "object",
    "payment_status": "payment",
    "payment_context": "payment",
    "concealment": "theft",
    "theft_attempt": "theft",
    "employee_action": "employee_response",
    "clothing": "appearance",
    "appearance_height": "appearance",
    "appearance_color": "appearance",
    "location": "location",
    "time": "time",
}


def normalize_arabic(text: str) -> str:
    text = ARABIC_DIACRITICS_RE.sub("", text or "")
    text = re.sub(r"[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _strip_outer_punct(text: str) -> str:
    return text.strip(" ،؛:.-\t")


def _is_locally_negated(text: str, term_variants: list[str]) -> bool:
    """Return True if any term in *term_variants* is directly preceded by a negation particle."""
    for term in term_variants:
        if re.search("(لم|لن|ما|لا)" + r"\s+" + term, text):
            return True
    return False

def _replace_connectors(text: str) -> str:
    replacements = [
        # ── دون + noun splits (payment separation) ─────────────────────
        (r"\bدون\s+المرور\s+(?:على|ب|الى|إلى)\s+(?:الصندوق|الكاشير|المحاسبة)\b", ". لم يدفع"),
        (r"\bدون\s+(?:الدفع|دفع)\b", ". لم يدفع"),
        (r"\bبدون\s+(?:الدفع|دفع)\b", ". لم يدفع"),
        (r"\bدون\s+المحاسبة\b", ". لم يدفع"),
        (r"\bدون\s+المرور\b", ". لم يمر"),
        # ────────────────────────────────────────────────────────────────
        (r"\bثم\b", "."),
        (r"\bبعدها\b", "."),
        (r"\bوبعدها\b", "."),
        (r"\bحيث\b", "."),
        (r"\bولكن\b", "."),
        (r"\bلكن\b", "."),
        (r"\bوهو\b", ". هو"),
        (r"\bوهي\b", ". هي"),
        (r"\bدون\s+أن\b", ". لم "),
        (r"\bدون\s+ان\b", ". لم "),
    ]
    updated = text
    for pattern, replacement in replacements:
        updated = re.sub(pattern, replacement, updated, flags=re.IGNORECASE)
    updated = re.sub(
        r"\s+و(?=(?:يحمل|يرتدي|يركب|ركب|استقل|خرج|دخل|اتجه|توجه|ذهب|يسير|وضع|أخذ|اخذ|أخفى|اخفى|دفع|"
        r"لم|كان|يحاول|ناداه|استوقفه))",
        ". ",
        updated,
        flags=re.IGNORECASE,
    )
    return updated


def segment_text_with_spans(text: str) -> list[dict[str, Any]]:
    transformed = _replace_connectors(PUNCT_RE.sub(".", text))
    segments: list[dict[str, Any]] = []
    cursor = 0
    for part in transformed.split("."):
        clean = _strip_outer_punct(part)
        normalized_clean = normalize_arabic(clean)
        if len(normalized_clean) < 2:
            continue
        idx = text.find(clean, cursor)
        if idx == -1:
            idx = text.find(clean)
        if idx == -1:
            source_span = None
            original_slice = clean
        else:
            source_span = [idx, idx + len(clean)]
            cursor = source_span[1]
            original_slice = text[source_span[0] : source_span[1]]
        segments.append(
            {
                "original_text": original_slice.strip() or clean,
                "normalized_text": normalized_clean,
                "source_span": source_span,
            }
        )
    return segments


def _detect_certainty_modality(text: str) -> tuple[str, str]:
    normalized = normalize_arabic(text).lower()
    if any(marker.lower() in normalized for marker in HEARSAY_MARKERS):
        return "low", "hearsay"
    if any(marker.lower() in normalized for marker in OPINION_MARKERS):
        return "low", "opinion"
    # Uncertainty markers take priority over generic low-certainty markers
    if any(marker.lower() in normalized for marker in UNCERTAINTY_MARKERS):
        return "low", "uncertain"
    if any(marker.lower() in normalized for marker in LOW_CERTAINTY_MARKERS):
        return "low", "inferred"
    if any(marker.lower() in normalized for marker in OBSERVATION_MARKERS):
        return "high", "observed"
    if normalized.startswith("كان ") or normalized.startswith("لم "):
        return "medium", "unknown"
    return "high", "unknown"


def _detect_subject(text: str) -> str:
    normalized = normalize_arabic(text).lower()
    for subject, patterns in SUBJECT_PATTERNS.items():
        if any(pattern.lower() in normalized for pattern in patterns):
            return subject
    return "suspect"


def _extract_time(text: str) -> str | None:
    match = TIME_RE.search(normalize_arabic(text))
    return match.group(0) if match else None


def _extract_location(text: str) -> str | None:
    match = LOCATION_RE.search(normalize_arabic(text))
    return match.group(0) if match else None


def _extract_vehicle(text: str) -> str | None:
    match = VEHICLE_RE.search(normalize_arabic(text))
    return match.group(1) if match else None


def _extract_object_phrase(text: str) -> str | None:
    normalized = normalize_arabic(text)
    for word in OBJECT_WORDS:
        if word in normalized:
            match = re.search(rf"({word}(?:\s+\S+){{0,2}})", normalized)
            if match:
                return match.group(1)
            return word
    return None


def _extract_clothing_phrase(text: str) -> str | None:
    normalized = normalize_arabic(text)
    match = re.search(r"(?:يرتدي|لابس|كان عليه|يلبس)\s+(.+)", normalized)
    if match:
        return match.group(1).strip()
    for item in ("سترة", "جاكيت", "بدلة", "عباءة", "كنزة"):
        if item in normalized:
            idx = normalized.find(item)
            return normalized[idx:idx + 30].strip()
    return None


def _derived_claims(claim: dict[str, Any]) -> list[dict[str, Any]]:
    text = claim["normalized_text"].lower()
    derived: list[dict[str, Any]] = []

    clothing_phrase = _extract_clothing_phrase(text)
    if clothing_phrase:
        clothing_claim = _set_claim_fields({**claim}, "clothing", "clothing", clothing_phrase, 0.84)
        derived.append(clothing_claim)

    if any(term in text for term in ("خرج", "غادر", "هرب")):
        movement_claim = _set_claim_fields({**claim}, "movement", "movement_state", "left_scene", 0.82)
        if not _is_locally_negated(text, ["يخرج", "خرج", "يغادر", "غادر"]):
            movement_claim["polarity"] = "positive"
        movement_claim["movement_subtype"] = "exit" if "خرج" in text else "leave"
        derived.append(movement_claim)

    if any(term in text for term in ("اتجه", "توجه", "ذهب", "باتجاه", "نحو", "الزقاق", "الشارع الرئيسي")):
        direction_value = "toward_alley" if "زقاق" in text else "toward_main_street" if "الشارع الرئيسي" in text or "الشارع الرييسي" in text else "direction"
        direction_claim = _set_claim_fields({**claim}, "movement", "movement_target", direction_value, 0.8)
        if not _is_locally_negated(text, ["يتجه", "اتجه", "يتوجه", "توجه", "يذهب", "ذهب"]):
            direction_claim["polarity"] = "positive"
        direction_claim["movement_subtype"] = "direction"
        derived.append(direction_claim)

    if any(word in text.split() for word in SPEED_WORDS):
        speed_claim = _set_claim_fields(
            {**claim},
            "movement",
            "speed",
            next(word for word in text.split() if word in SPEED_WORDS),
            0.82,
        )
        speed_claim["movement_subtype"] = "run" if speed_claim["value"] in {"بسرعة", "سريعا", "سريعاً", "مسرعا", "مسرعاً"} else "walk"
        derived.append(speed_claim)

    if any(term in text for term in ("يحمل حقيبة", "معه حقيبة", "يمسك حقيبة", "حقيبة بيده", "يحمل شنطة")):
        object_claim = _set_claim_fields({**claim}, "object", "object_presence", _extract_object_phrase(text) or "with_bag", 0.9)
        derived.append(object_claim)

    vehicle = _extract_vehicle(text)
    if vehicle and claim.get("relation") not in {"collision", "fall"} and any(term in text for term in ("ركب", "استقل", "سيارة", "مركبة")):
        vehicle_claim = _set_claim_fields({**claim}, "vehicle", "vehicle", vehicle, 0.9)
        derived.append(vehicle_claim)

    return derived


def _base_claim(witness_id: str, claim_id: str, segment: dict[str, Any]) -> dict[str, Any]:
    certainty, modality = _detect_certainty_modality(segment["original_text"])
    normalized_text = normalize_arabic(segment["normalized_text"])
    observation_negation = bool(OBSERVATION_NEGATION_RE.search(normalized_text))
    return {
        "claim_id": claim_id,
        "witness_id": witness_id,
        "original_text": segment["original_text"],
        "text": segment["original_text"],
        "normalized_text": normalized_text,
        "subject": _detect_subject(normalized_text),
        "relation": "general_action",
        "relation_group": "action",
        "value": normalized_text,
        "axis": "general",
        "event_tag": "general",
        "polarity": "negative" if NEGATION_RE.search(normalized_text) else "positive",
        "negation_type": "observation_negation" if observation_negation else ("factual_negation" if NEGATION_RE.search(normalized_text) else "none"),
        "movement_subtype": None,
        "certainty": certainty,
        "modality": modality,
        "time": _extract_time(normalized_text),
        "location": _extract_location(normalized_text),
        "source_span": segment["source_span"],
        "confidence": 0.6,
    }


def _set_claim_fields(claim: dict[str, Any], axis: str, relation: str, value: str, confidence: float) -> dict[str, Any]:
    claim["axis"] = axis
    claim["relation"] = relation
    claim["relation_group"] = RELATION_GROUPS.get(relation, axis)
    claim["value"] = value
    claim["confidence"] = confidence
    claim["event_tag"] = EVENT_TAG_BY_RELATION.get(relation, axis)
    return claim


def _set_movement_metadata(claim: dict[str, Any], subtype: str, value: str) -> dict[str, Any]:
    claim["movement_subtype"] = subtype
    claim["value"] = value
    return claim


def _classify_claim(claim: dict[str, Any]) -> dict[str, Any]:
    text = claim["normalized_text"].lower()

    # ── Priority 1: Arrival after event (witness temporal, NOT action/collision) ─
    if ARRIVAL_AFTER_EVENT_RE.search(text):
        claim["subject"] = "witness"
        return _set_claim_fields(claim, "time", "time", "arrived_after_event", 0.92)

    # ── Priority 2: Weapon / object claims (before generic action handlers) ──────
    has_weapon = (
        any(w in text for w in WEAPON_OR_TOOL_WORDS)
        or any(p in text for p in WEAPON_SHARP_PHRASES)
    )
    if has_weapon:
        has_hold = any(t in text for t in WEAPON_HOLD_TRIGGERS)
        has_absence = any(t in text for t in WEAPON_ABSENCE_TRIGGERS)
        if has_hold or has_absence:
            value = "weapon_absent" if (has_absence or claim["polarity"] == "negative") else "weapon_present"
            weapon_claim = _set_claim_fields(claim, "object", "object_presence", value, 0.9)
            weapon_claim["event_tag"] = "weapon"
            return weapon_claim

    # ── Priority 3: Uncertainty / limited-observation ─────────────────────────────
    if any(marker in text for marker in UNCERTAINTY_MARKERS):
        claim["modality"] = "uncertain"
        claim["certainty"] = "low"
        # Uncertainty negations are always observation-type, never factual
        if NEGATION_RE.search(text) or OBSERVATION_NEGATION_RE.search(text):
            claim["negation_type"] = "observation_negation"
        return _set_claim_fields(claim, "general", "general_action", text, 0.55)

    if any(term in text for term in ("صدم", "اصطدم", "دهس", "حادث")):
        value = "collision" if claim["polarity"] == "positive" else "no_collision"
        return _set_claim_fields(claim, "action", "collision", value, 0.95)

    if any(term in text for term in ("سقط", "تعثر")):
        return _set_claim_fields(claim, "action", "fall", "fall", 0.9)

    if any(term in text for term in ("لم يتوقف", "ما توقف", "لم يتوقف السائق")):
        return _set_claim_fields(claim, "driver_behavior", "driver_behavior", "did_not_stop", 0.9)

    if any(term in text for term in ("توقف", "توقف قليلا", "توقف قليلاً")):
        return _set_claim_fields(claim, "driver_behavior", "driver_behavior", "stopped", 0.82)

    if any(term in text for term in ("تباطأ", "تباطا", "أبطأ", "ابطا", "ابطل السرعة", "خفف السرعة", "خفف سرعته")):
        return _set_claim_fields(claim, "driver_behavior", "driver_behavior", "slowed_down", 0.8)

    if any(term in text for term in ("لم ينزل من السيارة", "ما نزل من السيارة", "لم يخرج من السيارة")):
        return _set_claim_fields(claim, "driver_behavior", "driver_behavior", "did_not_exit_vehicle", 0.9)

    if any(term in text for term in ("نزل من السيارة", "خرج من السيارة", "ترجل من السيارة", "ترجّل من السيارة")):
        return _set_claim_fields(claim, "driver_behavior", "driver_behavior", "exited_vehicle", 0.85)

    if any(term in text for term in ("تابع طريقه", "اكمل طريقه", "أكمل طريقه", "واصل السير", "واصل طريقه")):
        return _set_claim_fields(claim, "driver_behavior", "driver_behavior", "continued_driving", 0.84)

    if any(term in text for term in ("غادر بسرعة", "غادرت بسرعة", "هرب بالسيارة", "انطلق بسرعة")):
        return _set_claim_fields(claim, "driver_behavior", "driver_behavior", "left_quickly", 0.84)

    if any(term in text for term in ("لا يحمل صندوق", "لم يكن يحمل صندوق", "لم يكن يحمل اي صندوق", "بدون صندوق", "من دون صندوق", "لم يحمل صندوق")):
        return _set_claim_fields(claim, "object", "object_presence", "without_box", 0.96)

    if any(term in text for term in ("يحمل صندوق", "معه صندوق", "يمسك صندوق", "صندوق بيده", "كان يحمل صندوق")):
        return _set_claim_fields(claim, "object", "object_presence", "box", 0.92)

    if any(term in text for term in ("لم يكن يحمل اي حافظة", "لم يكن يحمل أي حافظة", "لم يحمل اي حافظة", "لم يحمل أي حافظة", "لم يحمل حافظة", "لا يحمل حافظة", "بدون حافظة", "من دون حافظة", "لم اره يحمل حافظة", "لم اره يحمل اي حافظة", "لم يكن معه حافظة", "بلا حافظة")):
        return _set_claim_fields(claim, "object", "object_presence", "without_container", 0.95)

    if any(term in text for term in ("يحمل حافظة", "معه حافظة", "يمسك حافظة", "حافظة بيده", "كان يحمل حافظة")):
        return _set_claim_fields(claim, "object", "object_presence", "with_container", 0.92)

    if any(term in text for term in ("بدون حقيبة", "من دون حقيبة", "ليس معه حقيبة", "لم يكن يحمل حقيبة", "بلا حقيبة", "لم ير احد يحمل حقيبة", "ما كان يحمل حقيبة", "لم يحمل حقيبة", "لا يحمل حقيبة", "لم يكن يحمل اي حقيبة", "لم يكن يحمل أي حقيبة", "لم يحمل اي حقيبة", "لم يحمل أي حقيبة", "ما يحمل حقيبة", "بدون اي حقيبة", "بدون أي حقيبة", "لم اره يحمل اي حقيبة", "لم اره يحمل حقيبة", "لم أره يحمل أي حقيبة", "لم أره يحمل حقيبة", "لم اشاهده يحمل حقيبة", "لم اشاهده يحمل اي حقيبة", "لم أشاهده يحمل حقيبة", "لم أشاهده يحمل أي حقيبة", "لم ار معه حقيبة", "لم ار معه اي حقيبة", "لم أر معه حقيبة", "لم أر معه أي حقيبة", "لم يكن معه حقيبة", "لم يكن معه اي حقيبة", "لم يكن معه أي حقيبة")):
        return _set_claim_fields(claim, "object", "object_presence", "without_bag", 0.95)

    if any(term in text for term in ("يحمل حقيبة", "معه حقيبة", "يمسك حقيبة", "حقيبة بيده", "يحمل شنطة", "يحمل حقيبه")):
        return _set_claim_fields(claim, "object", "object_presence", _extract_object_phrase(text) or "with_bag", 0.9)

    vehicle = _extract_vehicle(text)
    if vehicle and any(term in text for term in ("ركب", "استقل", "سيارة", "مركبة")):
        return _set_claim_fields(claim, "vehicle", "vehicle", vehicle, 0.9)

    if any(word in text.split() for word in SPEED_WORDS):
        speed = next(word for word in text.split() if word in SPEED_WORDS)
        speed_claim = _set_claim_fields(claim, "movement", "speed", speed, 0.82)
        speed_claim["movement_subtype"] = "run" if speed in {"بسرعة", "سريعا", "سريعاً", "مسرعا", "مسرعاً"} else "walk"
        return speed_claim

    if any(term in text for term in ("محاولة سرقة", "يحاول السرقة", "حاول سرقة", "لم تكن هناك محاولة سرقة", "لا توجد محاولة سرقة")):
        value = "theft_attempt" if claim["polarity"] == "positive" else "no_theft_attempt"
        return _set_claim_fields(claim, "theft_attempt", "theft_attempt", value, 0.95)

    if "لم يخف" in text or "لا يخفي" in text or "لم يضع شيئا في جيبه" in text:
        return _set_claim_fields(claim, "object", "concealment", "not_hidden", 0.96)

    if any(term in text for term in ("أخفى", "اخفى", "في جيبه", "بجيبه", "وضعه في جيبه", "وضعها في جيبه", "أدخله في جيبه")):
        return _set_claim_fields(claim, "object", "concealment", _extract_object_phrase(text) or "hidden_in_pocket", 0.94)

    if "لم يدفع" in text or "دون ان يدفع" in text or "دون أن يدفع" in text or "بدون ان يدفع" in text:
        return _set_claim_fields(claim, "payment", "payment_status", "unpaid", 0.98)

    if any(term in text for term in ("دفع", "سدد", "قام بالدفع")) and claim["polarity"] == "positive":
        return _set_claim_fields(claim, "payment", "payment_status", "paid", 0.94)

    if any(term in text for term in ("الصندوق", "للصندوق", "بالصندوق", "الكاشير", "للكاشير", "المحاسبة")) and any(
        term in text for term in ("اتجه", "توجه", "ذهب", "متجها", "مر على", "مر ب", "المرور")
    ):
        return _set_claim_fields(claim, "payment", "payment_context", "to_register", 0.82)

    if any(term in text for term in ("دخل", "دخلت")):
        if not _is_locally_negated(text, ["يدخل", "دخل", "دخلت"]):
            claim["polarity"] = "positive"
        movement_claim = _set_claim_fields(claim, "movement", "movement_state", "entered_scene", 0.8)
        if "الباب الخلفي" in text:
            movement_claim["value"] = "entered_back_door"
        return _set_movement_metadata(movement_claim, "enter", movement_claim["value"])

    if any(term in text for term in ("خرج", "غادر", "هرب")):
        if not _is_locally_negated(text, ["يخرج", "خرج", "يغادر", "غادر", "يهرب", "هرب"]):
            claim["polarity"] = "positive"
        movement_claim = _set_claim_fields(claim, "movement", "movement_state", "left_scene", 0.82)
        if "الباب الخلفي" in text:
            movement_claim["value"] = "left_back_door"
        return _set_movement_metadata(movement_claim, "exit" if "خرج" in text else "leave", movement_claim["value"])

    if any(term in text for term in ("ركض", "ركض باتجاه", "هرول")):
        if not _is_locally_negated(text, ["يركض", "ركض", "يهرول", "هرول"]):
            claim["polarity"] = "positive"
        movement_claim = _set_claim_fields(claim, "movement", "movement_state", "ran", 0.82)
        return _set_movement_metadata(movement_claim, "run", movement_claim["value"])

    if any(term in text for term in ("يمشي", "مشى", "سار")):
        if not _is_locally_negated(text, ["يمشي", "مشى", "يسير", "سار"]):
            claim["polarity"] = "positive"
        movement_claim = _set_claim_fields(claim, "movement", "movement_state", "walked", 0.78)
        return _set_movement_metadata(movement_claim, "walk", movement_claim["value"])

    if any(term in text for term in ("اتجه", "توجه", "ذهب", "باتجاه", "نحو")):
        if not _is_locally_negated(text, ["يتجه", "اتجه", "يتوجه", "توجه", "يذهب", "ذهب"]):
            claim["polarity"] = "positive"
        direction_value = "toward_alley" if "زقاق" in text else "toward_main_street" if "الشارع الرئيسي" in text or "الشارع الرييسي" in text else "direction"
        movement_claim = _set_claim_fields(claim, "movement", "movement_target", direction_value, 0.84)
        return _set_movement_metadata(movement_claim, "direction", movement_claim["value"])

    if any(term in text for term in ("ناداه", "استوقفه", "صرخ", "لاحقه", "تبعه", "أمسكه", "امسكه")):
        return _set_claim_fields(claim, "employee_response", "employee_action", text, 0.85)

    if any(term in text for term in ("كان يريد", "كان ينوي", "نية", "ينوي")):
        value = "criminal_intent" if claim["polarity"] == "positive" else "no_criminal_intent"
        return _set_claim_fields(claim, "intent", "intent", value, 0.75)

    if claim["time"]:
        return _set_claim_fields(claim, "time", "time", claim["time"], 0.8)

    if any(word in text.split() for word in LOCATION_WORDS):
        return _set_claim_fields(claim, "location", "location", claim["location"] or text, 0.78)

    clothing_phrase = _extract_clothing_phrase(text)
    if clothing_phrase:
        return _set_claim_fields(claim, "clothing", "clothing", clothing_phrase, 0.84)

    if any(token.startswith(tuple(normalize_arabic(word).lower() for word in HEIGHT_WORDS)) for token in text.split()):
        value = next(token for token in text.split() if token.startswith(tuple(normalize_arabic(word).lower() for word in HEIGHT_WORDS)))
        return _set_claim_fields(claim, "appearance", "appearance_height", value, 0.9)

    if any(token.startswith(tuple(normalize_arabic(word).lower() for word in COLOR_WORDS)) for token in text.split()):
        value = next(token for token in text.split() if token.startswith(tuple(normalize_arabic(word).lower() for word in COLOR_WORDS)))
        return _set_claim_fields(claim, "appearance", "appearance_color", value, 0.88)

    if any(term in text for term in ("أخذ", "اخذ", "حمل", "التقط")):
        return _set_claim_fields(claim, "action", "object_action", _extract_object_phrase(text) or "took_object", 0.8)

    return _set_claim_fields(claim, "action", "general_action", text, 0.62)


def validate_atomic_claim(claim: dict[str, Any]) -> dict[str, Any]:
    """
    Validate that a claim represents a single atomic fact.
    Returns {'valid', 'issues', 'event_tag', 'relation', 'polarity', 'value'}.
    """
    issues: list[str] = []
    text = claim.get("normalized_text", "")
    if claim.get("relation") == "general_action" and len(text.split()) > 7:
        issues.append("long general_action — may contain multiple events")
    connector_words = ["ثم", "بعدها", "ولكن", "لكن"]
    for word in connector_words:
        if re.search(rf"\\b{word}\\b", text):
            issues.append(f"contains connector '{word}' — splitting may be incomplete")
            break
    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "event_tag": claim.get("event_tag"),
        "relation": claim.get("relation"),
        "polarity": claim.get("polarity"),
        "value": claim.get("value"),
    }


def extract_claims_from_testimony(testimony: str, witness_id: str = "w1") -> list[dict[str, Any]]:
    segments = segment_text_with_spans(testimony)
    claims: list[dict[str, Any]] = []
    for index, segment in enumerate(segments, start=1):
        primary_claim = _classify_claim(_base_claim(witness_id, f"{witness_id}_c{index}", segment))
        segment_claims = [primary_claim]
        for derived_index, derived_claim in enumerate(_derived_claims(primary_claim), start=1):
            clone = {**derived_claim}
            clone["claim_id"] = f"{primary_claim['claim_id']}_d{derived_index}"
            segment_claims.append(clone)

        unique_segment_claims: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, str]] = set()
        for claim in segment_claims:
            key = (claim["axis"], claim["relation"], str(claim["value"]))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            unique_segment_claims.append(claim)

        for claim in unique_segment_claims:
            enrich_claim(claim)
            claims.append(claim)
        for claim in unique_segment_claims:
            if claim.get("time") and claim["relation"] != "time":
                time_claim = {**claim}
                time_claim["claim_id"] = f"{claim['claim_id']}_time"
                time_claim["axis"] = "time"
                time_claim["relation"] = "time"
                time_claim["relation_group"] = "time"
                time_claim["value"] = claim["time"]
                time_claim["confidence"] = min(0.9, claim["confidence"] + 0.05)
                enrich_claim(time_claim)
                claims.append(time_claim)
            if claim.get("location") and claim["relation"] != "location" and claim["axis"] in {"movement", "location"}:
                location_claim = {**claim}
                location_claim["claim_id"] = f"{claim['claim_id']}_location"
                location_claim["axis"] = "location"
                location_claim["relation"] = "location"
                location_claim["relation_group"] = "location"
                location_claim["value"] = claim["location"]
                location_claim["confidence"] = min(0.88, claim["confidence"] + 0.03)
                enrich_claim(location_claim)
                claims.append(location_claim)
    return claims


def process_testimony(testimony: str, witness_id: str = "w1") -> dict[str, Any]:
    segments = segment_text_with_spans(testimony)
    claims = extract_claims_from_testimony(testimony, witness_id=witness_id)
    atomic_validation = [validate_atomic_claim(c) for c in claims]
    flagged = [v for v in atomic_validation if not v["valid"]]
    return {
        "witness_id": witness_id,
        "original_text": testimony,
        "clean_text": normalize_arabic(testimony),
        "total_claims": len(claims),
        "claims": claims,
        # ── debug fields ──
        "split_segments": [s["original_text"] for s in segments],
        "atomic_validation": atomic_validation,
        "flagged_claims": flagged,
    }
