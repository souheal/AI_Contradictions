"""
Model 2 - ملخص القضية باستخدام Ollama
يأخذ مخرجات Model 1 فقط ويلخصها — لا يحلل ولا يكتشف تناقضات
"""

import os
import re
import requests
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL   = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/api/chat"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
MAX_ITEMS    = 15

AXIS_AR = {
    # المحاور الأساسية للنظام الحالي
    "action":    "الفعل",
    "location":  "الموقع",
    "object":    "الأشياء",
    "aggressor": "الجاني",
    "clothing":  "الملابس",
    "number":    "العدد",
    # محاور إضافية للتوافق مع حالات متنوعة
    "identity":          "الهوية",
    "time":              "الوقت",
    "appearance":        "المظهر",
    "general":           "عام",
    "movement":          "الحركة",
    "payment":           "الدفع",
    "intent":            "النية",
    "employee_response": "استجابة الموظف",
    "theft_attempt":     "محاولة السرقة",
    "vehicle":           "السيارة / المركبة",
    "driver_behavior":   "سلوك السائق",
    "speed":             "السرعة",
    "count":             "العدد",
    "event_sequence":    "تسلسل الأحداث",
    "sequence":          "تسلسل الأحداث",
    "general_action":    "الفعل العام",
    "aggressor":         "الجاني",
}


def build_summary_input(report: dict, extra: dict | None = None) -> str:
    sections = []
    extra = extra or {}

    # ── معلومات الضحايا ────────────────────────────────────────────────────────
    victims = extra.get("victims", [])
    if victims:
        lines = ["معلومات الضحايا:"]
        for v in victims:
            name = v.get("full_name", "مجهول")
            injury = v.get("injury_description", "")
            stmt = v.get("statements", "")
            line = f"  - {name}"
            if injury:
                line += f" | وصف الإصابة: {injury}"
            if stmt:
                line += f" | إفادة: {stmt}"
            lines.append(line)
        sections.append("\n".join(lines))

    # ── تقرير الطبيب الشرعي ───────────────────────────────────────────────────
    forensic = extra.get("forensic_summary", "")
    if forensic:
        sections.append(f"ملخص تقرير الطبيب الشرعي:\n  {forensic}")

    # ── الأدلة ─────────────────────────────────────────────────────────────────
    evidence = extra.get("evidence", [])
    if evidence:
        lines = ["الأدلة المادية والنصية:"]
        for i, e in enumerate(evidence, 1):
            desc = e.get("description", "")
            content = e.get("text_content", "")
            line = f"  {i}. {desc}"
            if content:
                line += f": {content}"
            lines.append(line)
        sections.append("\n".join(lines))

    # ── المشتبه بهم ───────────────────────────────────────────────────────────
    suspects = extra.get("suspects", [])
    if suspects:
        lines = ["المشتبه بهم:"]
        for s in suspects:
            name = s.get("full_name", "مجهول")
            charges = s.get("charges", "")
            stmt = s.get("statements", "")
            line = f"  - {name}"
            if charges:
                line += f" | التهم: {charges}"
            if stmt:
                line += f" | إفادة: {stmt}"
            lines.append(line)
        sections.append("\n".join(lines))

    # ── الشهود ─────────────────────────────────────────────────────────────────
    witness_scores = report.get("witness_scores", {})
    if witness_scores:
        lines = ["الشهود المشاركون في القضية:"]
        for wid in witness_scores:
            lines.append(f"  - {wid}")
        sections.append("\n".join(lines))

    # ── التناقضات المؤكدة ──────────────────────────────────────────────────────
    contradictions = report.get("contradictions", [])[:MAX_ITEMS]
    if contradictions:
        lines = ["التناقضات المؤكدة التي اكتشفها النظام:"]
        for i, item in enumerate(contradictions, 1):
            wa = item.get("witness_a", "")
            wb = item.get("witness_b", "")
            ta = item.get("claim_a", {}).get("text", "")
            tb = item.get("claim_b", {}).get("text", "")
            axis = AXIS_AR.get(item.get("axis", ""), item.get("axis", ""))
            severity = item.get("final", {}).get("severity", "")
            lines.append(
                f"  {i}. تناقض {severity} في موضوع ({axis}):\n"
                f"     {wa} قال: \"{ta}\"\n"
                f"     {wb} قال: \"{tb}\""
            )
        sections.append("\n".join(lines))
    else:
        sections.append("التناقضات المؤكدة التي اكتشفها النظام: لا توجد تناقضات مؤكدة.")

    # ── التناقضات المحتملة ─────────────────────────────────────────────────────
    possible = report.get("possible", [])[:MAX_ITEMS]
    if possible:
        lines = ["تناقضات محتملة (غير مؤكدة):"]
        for i, item in enumerate(possible, 1):
            wa = item.get("witness_a", "")
            wb = item.get("witness_b", "")
            ta = item.get("claim_a", {}).get("text", "")
            tb = item.get("claim_b", {}).get("text", "")
            axis = AXIS_AR.get(item.get("axis", ""), item.get("axis", ""))
            lines.append(
                f"  {i}. اختلاف محتمل في موضوع ({axis}):\n"
                f"     {wa} قال: \"{ta}\"\n"
                f"     {wb} قال: \"{tb}\""
            )
        sections.append("\n".join(lines))

    # ── نقاط الاتفاق ───────────────────────────────────────────────────────────
    agreements = report.get("agreements", [])[:MAX_ITEMS]
    if agreements:
        lines = ["النقاط التي اتفق عليها الشهود:"]
        for i, item in enumerate(agreements, 1):
            wa = item.get("witness_a", "")
            wb = item.get("witness_b", "")
            ta = item.get("claim_a", {}).get("text", "")
            tb = item.get("claim_b", {}).get("text", "")
            axis = AXIS_AR.get(item.get("axis", ""), item.get("axis", ""))
            lines.append(
                f"  {i}. اتفاق في موضوع ({axis}):\n"
                f"     {wa} قال: \"{ta}\"\n"
                f"     {wb} قال: \"{tb}\""
            )
        sections.append("\n".join(lines))

    # ── الملاحظات غير الحاسمة ─────────────────────────────────────────────────
    unknown = report.get("ignored_uncertain_claims", [])[:MAX_ITEMS]
    if unknown:
        lines = ["معلومات غير مؤكدة (أبدى الشاهد عدم تأكده):"]
        for i, item in enumerate(unknown, 1):
            wid = item.get("witness_id", "")
            text = item.get("text", "")
            lines.append(f"  {i}. {wid}: \"{text}\"")
        sections.append("\n".join(lines))

    # ── الشاهد الأكثر اختلافاً ────────────────────────────────────────────────
    outlier = report.get("outlier", {})
    if outlier.get("is_significant"):
        wid = outlier.get("witness_id", "")
        sections.append(
            f"ملاحظة: النظام رصد أن شهادة {wid} تختلف بشكل واضح عن بقية الشهود."
        )

    return "\n\n".join(sections)


def _build_overview(report: dict, extra: dict) -> str:
    parts = []
    victims = extra.get("victims", [])
    if victims:
        v = victims[0]
        name = v.get("full_name", "")
        injury = v.get("injury_description", "")
        stmt = v.get("statements", "")
        if name and injury:
            parts.append(f"تعرض {name} لـ{injury}.")
        if stmt:
            parts.append(stmt)
    forensic = extra.get("forensic_summary", "")
    if forensic and not parts:
        parts.append(forensic)
    witnesses = report.get("witness_scores", {})
    if witnesses:
        parts.append(f"أدلى {len(witnesses)} شهود بشهاداتهم حول الحادثة.")
    return " ".join(parts) if parts else "لا توجد بيانات كافية."


def _build_neutral_summary(report: dict) -> str:
    s = report.get("summary", {})
    total = s.get("total_witnesses", 0)
    contradictions = s.get("contradictions", 0)
    agreements = s.get("agreements", 0)
    parts = []
    if total:
        parts.append(f"شملت القضية {total} شهوداً.")
    if contradictions:
        parts.append(f"رصد النظام {contradictions} تناقض مؤكد بين الشهادات.")
    else:
        parts.append("لم يرصد النظام تناقضات مؤكدة بين الشهادات.")
    if agreements:
        parts.append(f"كما وُجدت {agreements} نقاط اتفاق بين الشهود.")
    outlier = report.get("outlier", {})
    if outlier.get("is_significant"):
        parts.append(f"شهادة {outlier.get('witness_id', '')} تختلف بشكل واضح عن بقية الشهود.")
    return " ".join(parts)


def build_prompt(text: str, overview: str, neutral_summary: str) -> tuple[str, str]:
    system_msg = """أنت ناسخ تقارير قضائية. مهمتك الوحيدة: نقل المعلومات الواردة إلى تقرير منسّق دون تغيير أي كلمة.

قواعد صارمة:
- لا تكتب أي كلمة غير موجودة في المعلومات — لا استثناء.
- لا تعيد الصياغة. انقل النص كما هو بالحرف.
- لا تستنتج ولا تفسر ولا تضيف.
- لا تستخدم أي لغة غير العربية.
- لا تصف أحداً بالكذب أو الصدق.
- لا تصدر أي حكم قانوني أو جنائي.
- لا تستخدم رموز ** أو * أو # أو ---.
- لا تغير ترتيب الأقسام الثمانية.
- في سابعاً: اذكر اسم الشاهد الفعلي فقط، بدون أي جملة تعليقية بعد الأقوال.
- في أولاً وثامناً: انقل النص المحدد حرفياً دون تعديل.
- استخدم "1." فقط في الترقيم، لا "1. 1.".
- إذا كان قسم فارغاً: اكتب "لا توجد بيانات" فقط.

الهيكل الإلزامي:

أولاً — نظرة عامة على القضية:
[انقل هذا النص حرفياً]

ثانياً — معلومات الضحايا:
[انقل ما تحت "معلومات الضحايا" حرفياً]

ثالثاً — تقرير الطبيب الشرعي:
[انقل ما تحت "ملخص تقرير الطبيب الشرعي" حرفياً]

رابعاً — الأدلة:
[انقل ما تحت "الأدلة المادية والنصية" مرقماً حرفياً]

خامساً — المشتبه بهم:
[انقل ما تحت "المشتبه بهم" حرفياً]

سادساً — ما اتفق عليه الشهود:
[انقل ما تحت "النقاط التي اتفق عليها الشهود" حرفياً بنفس العدد — إن لم يوجد: لا توجد نقاط اتفاق]

سابعاً — التناقضات بين الشهادات:
[انسخ كل بند من "التناقضات المؤكدة التي اكتشفها النظام" حرفياً بنفس الترقيم والأسماء والنصوص — إن لم يوجد: لا توجد تناقضات مؤكدة]

ثامناً — خلاصة محايدة:
[انقل هذا النص حرفياً]"""

    user_msg = f"""المعلومات:

{text}

---
نص أولاً (انقله حرفياً):
{overview}

نص ثامناً (انقله حرفياً):
{neutral_summary}"""

    return system_msg, user_msg


def call_ollama(system_msg: str, user_msg: str, retries: int = 2) -> str | None:
    for attempt in range(retries + 1):
        try:
            response = requests.post(
                OLLAMA_URL,
                headers={
                    "CF-Access-Skip-Interstitial": "true",
                    "User-Agent": "Mozilla/5.0 (compatible; ConsistencyAi/1.0)",
                    "ngrok-skip-browser-warning": "true",
                },
                json={
                    "model": OLLAMA_MODEL,
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user",   "content": user_msg},
                    ],
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
                timeout=180,
            )
            response.raise_for_status()
            return response.json()["message"]["content"].strip()
        except Exception as e:
            print(f"[Ollama summarizer] attempt {attempt+1}/{retries+1} error: {str(e)[:200]}")
            if attempt == retries:
                return None


def _clean_output(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"#+\s*", "", text)
    text = re.sub(r"^[-–—]{3,}$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"شهد(\s+\d)", r"شاهد\1", text)
    text = re.sub(r"سابع[اً]+", "سابعاً", text)
    text = re.sub(r"ثامن[اً]+", "ثامناً", text)
    return text.strip()


def _fallback_summary(report: dict) -> str:
    s = report.get("summary", {})
    contradictions = report.get("contradictions", [])
    agreements = report.get("agreements", [])
    outlier = report.get("outlier", {})

    lines = ["ملخص القضية (تلقائي):"]
    lines.append(f"عدد الشهود: {s.get('total_witnesses', 0)}")
    lines.append(f"تناقضات مؤكدة: {s.get('contradictions', 0)}")
    lines.append(f"تناقضات محتملة: {s.get('possible', 0)}")
    lines.append(f"نقاط اتفاق: {s.get('agreements', 0)}")

    if contradictions:
        lines.append("\nأبرز التناقضات:")
        for item in contradictions[:3]:
            ta = item.get("claim_a", {}).get("text", "")
            tb = item.get("claim_b", {}).get("text", "")
            wa = item.get("witness_a", "")
            wb = item.get("witness_b", "")
            axis = AXIS_AR.get(item.get("axis", ""), item.get("axis", ""))
            lines.append(f"  - ({axis}): {wa} قال \"{ta}\" بينما {wb} قال \"{tb}\"")

    if agreements:
        lines.append("\nأبرز نقاط الاتفاق:")
        for item in agreements[:3]:
            ta = item.get("claim_a", {}).get("text", "")
            wa = item.get("witness_a", "")
            wb = item.get("witness_b", "")
            lines.append(f"  - اتفق {wa} و{wb} على: \"{ta}\"")

    if outlier.get("is_significant"):
        lines.append(
            f"\nالشاهد الأكثر اختلافاً: {outlier.get('witness_id')} "
            f"(درجة الاتساق: {outlier.get('consistency_score', 0):.0%})"
        )

    return "\n".join(lines)


def generate_case_summary(report: dict, extra: dict | None = None) -> str:
    extra = extra or {}
    text = build_summary_input(report, extra)
    if not text.strip():
        return "لا توجد بيانات كافية لتلخيص القضية."

    overview = _build_overview(report, extra)
    neutral_summary = _build_neutral_summary(report)
    system_msg, user_msg = build_prompt(text, overview, neutral_summary)

    result = call_ollama(system_msg, user_msg)

    if result:
        return _clean_output(result)
    return _fallback_summary(report)
