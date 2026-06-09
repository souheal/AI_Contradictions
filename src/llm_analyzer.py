"""
محلل التناقضات باستخدام Ollama (qwen2.5:7b) — نهج 3 hops.
"""

import json
import os
import re
import time
import requests
from dotenv import load_dotenv

load_dotenv()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_URL   = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/api/chat"


def _ollama_reachable() -> bool:
    """فحص سريع قبل الإرسال — يتجنب الانتظار الطويل لو Ollama مو شغال."""
    try:
        base = OLLAMA_URL[: -len("/api/chat")]
        requests.get(f"{base}/api/tags", timeout=3)
        return True
    except Exception:
        return False


# ─────────────────────────────────────────────
# Ollama call
# ─────────────────────────────────────────────
def _chat(system: str, user: str, timeout: int = 300, retries: int = 2) -> str | None:
    if not _ollama_reachable():
        print("[LLM] Ollama not reachable — skipping to symbolic engine")
        return None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(
                OLLAMA_URL,
                headers={
                    "CF-Access-Skip-Interstitial": "true",
                    "User-Agent": "Mozilla/5.0 (compatible; ConsistencyAi/1.0)",
                    "ngrok-skip-browser-warning": "true",
                },
                json={
                    "model": OLLAMA_MODEL,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user},
                    ],
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
                timeout=timeout,
            )
            resp.raise_for_status()
            return resp.json()["message"]["content"].strip()
        except Exception as e:
            print(f"[LLM] Ollama error (attempt {attempt}/{retries}): {str(e)[:200]}")
            if attempt < retries:
                time.sleep(3)
    return None


def _extract_json(text: str) -> dict:
    text = text.strip()
    if "```" in text:
        for part in text.split("```"):
            part = part.strip().lstrip("json").strip()
            if part.startswith("{"):
                text = part
                break
    start = text.find("{")
    end = text.rfind("}") + 1
    if start != -1 and end > start:
        text = text[start:end]
    return json.loads(text)


# ─────────────────────────────────────────────
# Hop 1 — استخرج التفاصيل من كل شهادة
# ─────────────────────────────────────────────
def _hop1_extract(witnesses: dict) -> str | None:
    lines = "\n".join(f"{name}: {text}" for name, text in witnesses.items())
    system = (
        "أنت محلل قضائي خبير ومتخصص في فهم السياق واستنتاج المعلومات الضمنية. "
        "تقرأ الشهادات على طبقتين: ما قيل صراحة، وما يمكن استنتاجه من السياق والعلاقات السببية."
    )
    user = f"""فيما يلي شهادات الشهود في قضية جنائية:

{lines}

المطلوب: لكل شاهد، اقرأ شهادته مرتين:

القراءة الأولى — المعلومة الصريحة:
ما قاله الشاهد حرفياً بدون أي إضافة.

القراءة الثانية — المعلومة الضمنية:
ماذا يعني ما قاله؟ استخدم التفكير السببي العام:
• إذا شخص يحمل أداة ملطخة بالدم وآخر سقط في نفس اللحظة → من استخدم الأداة؟
• إذا شخص يهرب أو يغادر بسرعة بعد الحادثة → ماذا يوحي ذلك؟
• إذا شخص يبدو مصدوماً أو خائفاً → ما دلالة ذلك؟
• إذا حدث A ثم حدث B مباشرة → ما العلاقة السببية؟
• من كان في موضع القوة؟ من كان الطرف الأضعف؟
هذه القواعد عامة تنطبق على أي نوع من القضايا.

ثم حدد الأشخاص الفعليين في الحادثة لتجنب الخلط بينهم لاحقاً.

أعد JSON فقط:
{{
  "witnesses_details": {{
    "اسم الشاهد": {{
      "witness_location": "مكان الشاهد",
      "time": "التوقيت أو null",
      "people_seen": [
        {{
          "role": "دور الشخص في الحادثة",
          "explicit": "ما قاله الشاهد حرفياً عن هذا الشخص",
          "implicit": "ما يمكن استنتاجه من السياق",
          "clothing": "الملابس أو null",
          "carrying": "ما يحمله أو null",
          "actions": ["فعل 1", "فعل 2"]
        }}
      ],
      "event_sequence": ["الحدث الأول", "الحدث الثاني"],
      "initiator_explicit": "من بدأ الفعل صراحة أو null",
      "initiator_implicit": "من يُستنتج أنه بدأ من السياق أو null"
    }}
  }},
  "scene_participants": [
    {{
      "role": "دور الشخص",
      "identity_clues": "أبرز ما يميزه عبر الشهادات"
    }}
  ]
}}"""
    return _chat(system, user, timeout=300)


# ─────────────────────────────────────────────
# Hop 2 — استنتج التعارضات
# ─────────────────────────────────────────────
def _hop2_reason(witnesses: dict, hop1_result: str) -> str | None:
    lines = "\n".join(f"{name}: {text}" for name, text in witnesses.items())
    system = """أنت محلل قضائي متخصص في كشف التناقضات بين شهادات الشهود.
مهمتك إيجاد كل تناقض ممكن — لا تتجاهل شيئاً.

━━ تعريف التناقض الحقيقي ━━
شاهدان يتحدثان عن نفس الشخص أو نفس الحدث في نفس اللحظة ويعطيان معلومات لا يمكن أن تكون صحيحة معاً في آنٍ واحد.

━━ ما ليس تناقضاً — لاحظ: هذه القائمة تُحدد متى لا تُضيف تناقضاً فقط، لا تستخدمها كسبب في حقل reason ━━
• شاهدان يصفان شخصين فعلاً مختلفين (شخص A ≠ شخص B في الواقع) — لكن إذا كان كلاهما يتحدث عن الجاني نفسه فهو تناقض
• تسلسل زمني: شخص في مكان ثم في مكان آخر لاحقاً — ليس تناقضاً
• تفاصيل تكميلية لا تتعارض منطقياً

━━ "لم أرَ" يُعدّ تناقضاً إذا كان الشاهدان في نفس المكان والوقت ━━
"لم أرَ سلاحاً" + "كان يحمل مسدساً" = تناقض مؤكد [object]
"لم يكن هناك شخص ثالث" + "رأيت شخصاً ثالثاً" = تناقض مؤكد [identity]

━━ محاور التناقض — استخدم هذه الأسماء بالضبط ━━
clothing  → لون أو نوع ملابس نفس الشخص (جاكيت أسود vs قميص رمادي)
object    → أداة أو شيء يحمله نفس الشخص (مسدس vs سكين، حقيبة حمراء vs سوداء، وجود سلاح vs غيابه)
sound     → صوت أو ضجة ناتجة عن الحادثة (طلقة نارية vs صوت زجاج، انفجار vs صمت)
action    → طريقة حدوث الفعل أو سلوك الشخص (مثال: "دفعه" vs "سقط وحده" عن نفس الضحية = تناقض action عالي)
aggressor → من بدأ الاعتداء أو من الجاني الرئيسي
number    → أعداد وكميات (طلقات، أشخاص، مرات)
identity  → هوية شخص معين (هل الجاني هو X أم Y؟)
location  → مكان حدوث شيء محدد في نفس اللحظة
time      → توقيت حدث معين إذا كان الشاهدان يتحدثان عن نفس اللحظة
general   → أي تناقض لا ينتمي لما سبق

━━ قواعد الخطورة severity — اتبعها بدقة ━━
عالي:
• الجاني مختلف تماماً (شخص آخر) بين شاهدين [aggressor / identity]
• نوع السلاح مختلف (مسدس vs سكين) [object]
• عدد الطلقات أو الأشخاص مختلف [number]
• ملابس الجاني مختلفة تماماً (لون مختلف كلياً) [clothing]
• وجود سلاح عند أحد الشهود وغيابه عند آخر مع نفس الجاني [object]

متوسط:
• لون حقيبة مختلف [object]
• صوت الحادثة مختلف (طلقة vs زجاج) [sound]
• تفاصيل الفعل تتعارض [action]

منخفض:
• تناقض جزئي أو يحتاج تحقق إضافي

━━ ترتيب البحث — ابحث في كل محور بالترتيب التالي ━━
① number   — أي عدد أو كمية مختلفة عن نفس الحدث → دائماً تناقض مؤكد
② identity/aggressor — هل الجاني نفسه في كل الشهادات أم شخص مختلف؟ راجع كل شهادة
③ clothing  — اجمع أوصاف ملابس الجاني الرئيسي من كل الشهادات، قارنها
④ object    — السلاح، الأداة، الحقيبة أو أي شيء يحمله الجاني — نوعه ولونه ووجوده أو غيابه
⑤ sound     — ماذا سمع كل شاهد؟ طلقة نارية؟ صوت زجاج؟ صراخ? قارن الأصوات المذكورة
⑥ action    — هل وصف الفعل متناقض بين شاهدين عن نفس اللحظة؟
   تنبيه مهم: "شخص دفع ضحية" vs "الضحية سقطت وحدها" = تناقض action عالي، وليس اتفاقاً
   لا تضع شاهدين في agreements إذا كان أحدهما يُثبت فعلاً والآخر ينفيه
⑦ location/time — فقط إذا كان الشاهدان يتحدثان عن نفس اللحظة بالضبط

━━ قاعدة reason — مهمة جداً ━━
حقل reason يجب أن يشرح لماذا المعلومتان لا يمكن أن تكونا صحيحتين معاً.
مثال صحيح: "الجاني لا يمكن أن يحمل مسدساً وسكيناً في نفس الوقت — نوع السلاح متناقض"
مثال صحيح: "الجاكيت لا يمكن أن يكون أسود ورمادياً في نفس اللحظة"
مثال صحيح: "الجاني لا يمكن أن يكون شخصين مختلفين في نفس الحادثة"
✗ لا تكتب: "شاهدان يصفان شخصين مختلفين" كسبب — هذا ليس شرحاً للتناقض

━━ قاعدة outlier ━━
الـ outlier هو الشاهد الذي يتناقض مع أكبر عدد من الشهود الآخرين، أو يذكر جانياً مختلفاً تماماً عن بقية الشهود.
إذا كان شاهد واحد فقط يرى جانياً مختلفاً → هو الـ outlier حتماً.

━━ قواعد منع التكرار ━━
• نفس الزوج بمحاور مختلفة = تناقضات منفصلة، أضفها جميعاً
• نفس الزوج بنفس المحور = اختر الأقوى فقط
• إذا وضعت زوجاً في contradictions بمحور → لا تضعه في agreements بنفس المحور
• الأعداد المختلفة عن نفس الحدث → دائماً contradictions وليس possible"""

    user = f"""الشهادات الأصلية:
{lines}

التفاصيل المستخرجة (Hop 1):
{hop1_result}

المطلوب: ابحث منهجياً في كل محور بالترتيب المذكور، وحدد:
1. التناقضات المؤكدة (contradictions): معلومتان لا يمكن أن تكونا صحيحتين معاً
2. التناقضات المحتملة (possible): تعارض جزئي أو يحتاج تحققاً
3. نقاط الاتفاق (agreements): معلومة يؤكدها شاهدان أو أكثر
4. الـ outlier: الشاهد الأكثر اختلافاً (انظر قاعدة outlier أعلاه)

تحقق بالترتيب:
• هل ذكر أي شاهد أعداداً مختلفة عن نفس الحدث؟ [number]
• هل الجاني الرئيسي موصوف بشخصية مختلفة تماماً في أي شهادة؟ [identity/aggressor]
• هل ملابس الجاني مختلفة بين الشهادات؟ [clothing]
• هل السلاح أو الأداة أو الحقيبة مختلفة؟ [object]
• هل الأصوات المسموعة تتناقض؟ [sound]
• هل طريقة الفعل متناقضة؟ [action]

أعد JSON فقط:
{{
  "contradictions": [
    {{
      "witness_a": "اسم الشاهد الأول",
      "witness_b": "اسم الشاهد الثاني",
      "axis": "المحور من القائمة أعلاه",
      "same_person_or_event": "الشخص أو الحدث المشترك",
      "conflict_a": "ما قاله الشاهد الأول بالضبط",
      "conflict_b": "ما قاله الشاهد الثاني بالضبط",
      "severity": "عالي أو متوسط أو منخفض",
      "reason": "المعلومتان X وY لا يمكن أن تكونا صحيحتين معاً لأن..."
    }}
  ],
  "possible": [
    {{
      "witness_a": "اسم الشاهد الأول",
      "witness_b": "اسم الشاهد الثاني",
      "axis": "المحور",
      "conflict_a": "ما قاله الأول",
      "conflict_b": "ما قاله الثاني",
      "reason": "لماذا هو محتمل وليس مؤكداً"
    }}
  ],
  "agreements": [
    {{
      "witness_a": "اسم الشاهد الأول",
      "witness_b": "اسم الشاهد الثاني",
      "axis": "المحور",
      "shared_fact": "المعلومة المشتركة"
    }}
  ],
  "outlier": "اسم الشاهد الأكثر اختلافاً"
}}"""
    return _chat(system, user, timeout=300)


# ─────────────────────────────────────────────
# Hop 3 — استخرج الجمل الحرفية
# ─────────────────────────────────────────────
def _hop3_spans(witnesses: dict, hop2_result: str) -> str | None:
    lines = "\n".join(f"{name}: {text}" for name, text in witnesses.items())
    system = (
        "أنت ناسخ قضائي دقيق. مهمتك الوحيدة هي اقتباس الجمل الحرفية من الشهادات "
        "التي تُثبت كل تناقض أو اتفاق. لا تعدّل النص ولا تلخصه ولا تضف شيئاً."
    )
    user = f"""الشهادات الأصلية:
{lines}

التناقضات والاتفاقيات المحددة (Hop 2):
{hop2_result}

المطلوب: لكل عنصر في القائمة أعلاه، اقتبس الجملة الحرفية بالضبط من الشهادة الأصلية.

قواعد الاقتباس:
- انسخ النص كما هو تماماً من الشهادة الأصلية
- claim_a يجب أن يكون نصاً موجوداً حرفياً في شهادة witness_a
- claim_b يجب أن يكون نصاً موجوداً حرفياً في شهادة witness_b
- إذا لم تجد جملة حرفية تثبت التناقض في شهادة أحد الطرفين، اكتب: "لم يذكر هذا صراحة"
- لا تكتب جملاً من عندك ولا تقتبس من شهادة شاهد آخر

أعد JSON فقط:
{{
  "contradictions": [
    {{
      "witness_a": "اسم الشاهد الأول",
      "witness_b": "اسم الشاهد الثاني",
      "axis": "المحور",
      "claim_a": "الجملة الحرفية من شهادة الشاهد الأول",
      "claim_b": "الجملة الحرفية من شهادة الشاهد الثاني",
      "severity": "عالي أو متوسط أو منخفض",
      "reason": "سبب التناقض"
    }}
  ],
  "possible": [
    {{
      "witness_a": "اسم الشاهد الأول",
      "witness_b": "اسم الشاهد الثاني",
      "axis": "المحور",
      "claim_a": "الجملة الحرفية من شهادة الشاهد الأول",
      "claim_b": "الجملة الحرفية من شهادة الشاهد الثاني",
      "reason": "سبب الاحتمالية"
    }}
  ],
  "agreements": [
    {{
      "witness_a": "اسم الشاهد الأول",
      "witness_b": "اسم الشاهد الثاني",
      "axis": "المحور",
      "claim_a": "الجملة الحرفية من شهادة الشاهد الأول",
      "claim_b": "الجملة الحرفية من شهادة الشاهد الثاني"
    }}
  ],
  "outlier": "اسم الشاهد الأكثر اختلافاً عن الباقين"
}}"""
    return _chat(system, user, timeout=300)


# ─────────────────────────────────────────────
# Hop 4 — تحقق وتصفية النتائج
# ─────────────────────────────────────────────
def _hop4_verify(witnesses: dict, hop3_result: str) -> str | None:
    lines = "\n".join(f"{name}: {text}" for name, text in witnesses.items())
    system = (
        "أنت قاضٍ خبير يراجع تقرير تناقضات قبل اعتماده. "
        "مهمتك الوحيدة هي التحقق من كل تناقض واتفاق بدقة شديدة وإزالة الأخطاء."
    )
    user = f"""الشهادات الأصلية:
{lines}

النتائج المقترحة للمراجعة:
{hop3_result}

المطلوب — خطوتان:

━━ الخطوة 1: تحقق من كل تناقض موجود ━━
① هل claim_a موجود فعلاً بالنص في شهادة witness_a؟ إذا لا → انقله لـ possible
② هل claim_b موجود فعلاً بالنص في شهادة witness_b؟ إذا لا → انقله لـ possible
③ هل الشاهدان يتحدثان عن نفس الشخص أو الحدث؟ إذا لا → احذفه
④ هل reason يشرح لماذا المعلومتان لا تتوافقان؟ إذا كان reason يقول "شاهدان يصفان شخصين مختلفين" فقط → أعد كتابته ليشرح التعارض الفعلي

━━ الخطوة 2: ابحث عن تناقضات ضائعة في هذه المحاور بالترتيب ━━
A) sound — هل سمع شاهدان أصواتاً مختلفة عن نفس اللحظة؟ (طلقة نارية vs صوت زجاج vs انفجار vs صمت)
   إذا نعم → أضف تناقض [sound، خطورة متوسط أو عالي]

B) object — هل يوجد تناقض في نوع السلاح أو لون/وجود الحقيبة لم يُذكر في النتائج؟
   مثال: مسدس vs سكين → object، عالي
   مثال: حقيبة حمراء vs سوداء → object، متوسط

C) identity/aggressor — هل شاهد يذكر جانياً مختلفاً تماماً (شخص آخر) بينما البقية يتحدثون عن جانٍ واحد؟
   إذا نعم → أضف تناقض [identity أو aggressor، عالي]، وتأكد أن هذا الشاهد هو الـ outlier

D) number — هل أعداد مذكورة في الشهادات تتناقض ولم تُذكر؟

E) action — راجع كل agreements موجودة: هل أي منها يحتوي على شاهد يُثبت فعلاً وآخر ينفيه؟
   مثال خاطئ يجب تصحيحه: شاهد أ "دفعه" + شاهد ب "سقط وحده" موضوعين في agreements → انقلهما لـ contradictions [action، عالي]
   القاعدة: إثبات فعل + نفي نفس الفعل = تناقض دائماً، حتى لو الحدث مشترك

━━ الخطوة 3: صحّح الـ outlier ━━
الـ outlier يجب أن يكون الشاهد الذي يختلف أكثر من غيره:
• إذا كان شاهد يذكر جانياً مختلفاً تماماً → هو الـ outlier
• إذا تعارض شاهد مع 3 آخرين → هو الـ outlier
• لا تختر شاهداً يتفق مع الأغلبية كـ outlier

أعد نفس هيكل JSON مع التصحيحات والإضافات، بدون شرح خارج JSON.

أعد JSON فقط:
{{
  "contradictions": [
    {{
      "witness_a": "اسم الشاهد الأول",
      "witness_b": "اسم الشاهد الثاني",
      "axis": "المحور",
      "claim_a": "الجملة الحرفية من شهادة الشاهد الأول",
      "claim_b": "الجملة الحرفية من شهادة الشاهد الثاني",
      "severity": "عالي أو متوسط أو منخفض",
      "reason": "سبب التناقض"
    }}
  ],
  "possible": [
    {{
      "witness_a": "اسم الشاهد الأول",
      "witness_b": "اسم الشاهد الثاني",
      "axis": "المحور",
      "claim_a": "الجملة الحرفية من شهادة الشاهد الأول",
      "claim_b": "الجملة الحرفية من شهادة الشاهد الثاني",
      "reason": "سبب الاحتمالية"
    }}
  ],
  "agreements": [
    {{
      "witness_a": "اسم الشاهد الأول",
      "witness_b": "اسم الشاهد الثاني",
      "axis": "المحور",
      "claim_a": "الجملة الحرفية من شهادة الشاهد الأول",
      "claim_b": "الجملة الحرفية من شهادة الشاهد الثاني"
    }}
  ],
  "outlier": "اسم الشاهد الأكثر اختلافاً عن الباقين"
}}"""
    return _chat(system, user, timeout=300)


# ─────────────────────────────────────────────
# Format & Build
# ─────────────────────────────────────────────
def _split_witnesses(field: str) -> list[str]:
    """يقسم حقل الشاهد إذا كان فيه أكثر من شاهد مجمّعين."""
    import re
    parts = re.split(r'\s+و\s+|،\s*|,\s*', field.strip())
    return [p.strip() for p in parts if p.strip()]


def _to_str(val) -> str:
    if isinstance(val, list):
        return " ".join(str(v) for v in val)
    return str(val) if val else ""


def _format_item(item: dict, verdict: str) -> list[dict]:
    axis = _to_str(item.get("axis", "general")).strip()
    severity = _to_str(item.get("severity", "متوسط")).strip() if verdict == "contradiction" else None
    reason = _to_str(item.get("reason", "")).strip()
    claim_a = _to_str(item.get("claim_a", "")).strip()
    claim_b = _to_str(item.get("claim_b", "")).strip()

    witnesses_a = _split_witnesses(item.get("witness_a", ""))
    witnesses_b = _split_witnesses(item.get("witness_b", ""))

    results = []
    for wa in witnesses_a:
        for wb in witnesses_b:
            if wa == wb:
                continue
            results.append({
                "witness_a": wa,
                "witness_b": wb,
                "axis": axis,
                "claim_a": {"text": claim_a, "axis": axis},
                "claim_b": {"text": claim_b, "axis": axis},
                "final": {"verdict": verdict, "severity": severity, "evidence": "llm"},
                "rule": {"reasons": [reason] if reason else []},
            })
    return results


def _item_key(a: str, b: str, axis: str) -> tuple:
    """نفس الزوج بمحاور مختلفة = تناقضات مختلفة، لكن نفس الزوج بنفس المحور = مكرر."""
    return (frozenset([a.strip(), b.strip()]), axis.strip().lower())


def _build_report(data: dict, witnesses: dict) -> dict:
    seen_keys: set[tuple] = set()

    contradictions = []
    for c in data.get("contradictions", []):
        if not (c.get("witness_a") and c.get("claim_a") and c.get("claim_b")):
            continue
        if c.get("claim_b", "").strip() == "لم يذكر هذا صراحة":
            continue
        for item in _format_item(c, "contradiction"):
            key = _item_key(item["witness_a"], item["witness_b"], item["axis"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            contradictions.append(item)

    possible = []
    for p in data.get("possible", []):
        if not (p.get("witness_a") and p.get("claim_a") and p.get("claim_b")):
            continue
        if p.get("claim_b", "").strip() == "لم يذكر هذا صراحة":
            continue
        for item in _format_item(p, "possible_contradiction"):
            key = _item_key(item["witness_a"], item["witness_b"], item["axis"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            possible.append(item)

    agreements = []
    for ag in data.get("agreements", []):
        if not (ag.get("witness_a") and ag.get("claim_a") and ag.get("claim_b")):
            continue
        if ag.get("claim_a", "").strip() == "لم يذكر هذا صراحة":
            continue
        ws_a = _split_witnesses(ag.get("witness_a", ""))
        ws_b = _split_witnesses(ag.get("witness_b", ""))
        axis = ag.get("axis", "general").strip()
        for wa in ws_a:
            for wb in ws_b:
                if wa == wb:
                    continue
                key = _item_key(wa, wb, axis)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                agreements.append({
                    "witness_a": wa,
                    "witness_b": wb,
                    "axis": axis,
                    "claim_a": {"text": ag.get("claim_a", "").strip(), "axis": axis},
                    "claim_b": {"text": ag.get("claim_b", "").strip(), "axis": axis},
                })

    n = len(witnesses)
    return {
        "summary": {
            "total_witnesses": n,
            "total_claims": sum(len(t.split(".")) for t in witnesses.values()),
            "total_pairs": n * (n - 1) // 2,
            "contradictions": len(contradictions),
            "possible": len(possible),
            "agreements": len(agreements),
        },
        "outlier": {
            "witness_id": data.get("outlier", ""),
            "is_significant": bool(data.get("outlier")),
            "consistency_score": None,
            "gap_from_next": None,
        },
        "contradictions": contradictions,
        "possible": possible,
        "agreements": agreements,
    }


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def llm_analyze(witnesses: dict) -> dict | None:
    """4-hop analysis via Ollama."""
    print("[LLM] Hop 1 — extracting details...")
    hop1_raw = _hop1_extract(witnesses)
    if not hop1_raw:
        return None

    print("[LLM] Hop 2 — reasoning contradictions...")
    hop2_raw = _hop2_reason(witnesses, hop1_raw)
    if not hop2_raw:
        return None

    print("[LLM] Hop 3 — extracting spans...")
    hop3_raw = _hop3_spans(witnesses, hop2_raw)
    if not hop3_raw:
        return None

    print("[LLM] Hop 4 — verifying and catching missed contradictions...")
    hop4_raw = _hop4_verify(witnesses, hop3_raw)

    final_raw = hop4_raw if hop4_raw else hop3_raw

    try:
        data = _extract_json(final_raw)
        print("[LLM] 4-hop analysis complete")
        return _build_report(data, witnesses)
    except Exception as e:
        print(f"[LLM] JSON parse error on hop4: {e}")
        try:
            data = _extract_json(hop3_raw)
            print("[LLM] Using hop3 result as fallback")
            return _build_report(data, witnesses)
        except Exception:
            try:
                data = _extract_json(hop2_raw)
                print("[LLM] Using hop2 result as fallback")
                return _build_report(data, witnesses)
            except Exception:
                return None
