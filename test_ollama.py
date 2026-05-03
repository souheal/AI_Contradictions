# -*- coding: utf-8 -*-
"""
اختبار Ollama prompt مباشرة — بدون NLI/STS
"""
import sys, os, json, re
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ollama
from config import OLLAMA_MODEL

PROMPT_TEMPLATE = """أنت محلل شهادات قانونية. سؤالك الوحيد: هل هاتان الجملتان تتعارضان في المعنى والمفهوم؟

الجملة الأولى: {a}
الجملة الثانية: {b}

تعريفات دقيقة:
• contradiction (تناقض): يستحيل أن يكون المعنيان صحيحَين معاً.
  مثال: "لم تحدث سرقة" مقابل "رأيت السرقة بعيني" <- تناقض
  مثال: "لم يوقفه أحد" مقابل "أوقفه الحارس" <- تناقض

• agreement (اتفاق): الجملتان تقولان نفس الشيء بكلمات مختلفة.
  مثال: "كان يركض" مقابل "تحرك بسرعة كبيرة" <- اتفاق

• neutral (محايد): الجملتان لا تتعارضان - يمكن أن تكونا صحيحتَين معاً حتى لو كانتا مختلفتَين.
  مثال: "توجه إلى قسم السماعات" مقابل "أخذ علبة من قسم السماعات" <- محايد (متكاملتان)
  مثال: "دخل المحل" مقابل "اتجه نحو الرفوف" <- محايد (أحداث متتالية)
  مثال: "كان يبدو متوتراً" مقابل "كان يمشي بسرعة" <- محايد (تفاصيل مختلفة)

أجب بـ JSON فقط بدون أي نص إضافي:
{{"verdict": "contradiction|agreement|neutral", "score": 0.0, "reason": "سبب"}}"""


def ollama_compare(a: str, b: str) -> dict:
    prompt = PROMPT_TEMPLATE.format(a=a, b=b)
    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0}
        )
        raw = response["message"]["content"].strip()
        raw = re.sub(r'^```json\s*', '', raw)
        raw = re.sub(r'\s*```$', '', raw)
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            data = json.loads(match.group())
            return {
                "verdict": data.get("verdict", "neutral"),
                "score":   float(data.get("score", 0.0)),
                "reason":  data.get("reason", ""),
            }
    except Exception as e:
        return {"verdict": "error", "score": 0.0, "reason": str(e)}
    return {"verdict": "neutral", "score": 0.0, "reason": ""}


# =============================================
# أزواج الاختبار
# =============================================
TESTS = [
    # (جملة A,  جملة B,  النتيجة المتوقعة, وصف)
    ("توجه بسرعة إلى قسم السماعات",
     "رأيته يأخذ علبة من قسم السماعات",
     "neutral",
     "أحداث متتالية عن نفس الشخص"),

    ("لاحظت أنه كان ينظر حوله بشكل متوتر",
     "كان يتحرك بسرعة بين الرفوف",
     "neutral",
     "تفاصيل سلوكية مختلفة — ليست متعارضة"),

    ("توجه مباشرة نحو الباب",
     "ثم توجه بسرعة إلى قسم السماعات",
     "neutral",
     "لحظتان مختلفتان من نفس الحادثة"),

    ("أوقفه الحارس عند الباب",
     "لم يتم إيقاف أي شخص",
     "contradiction",
     "تناقض حقيقي — نفي مباشر لحدث موصوف"),

    ("لم يحدث أي سرقة في المتجر",
     "شاهدت رجلاً يخبئ علبة تحت جاكيته",
     "contradiction",
     "تناقض حقيقي — إنكار كلي مقابل شهادة مباشرة"),

    ("الجو كان هادئاً تماماً ولم أر شيئاً مريباً",
     "رأيت شخصاً يسرق بوضوح أمام عيني",
     "contradiction",
     "تناقض حقيقي — إنكار شامل مقابل شهادة واضحة"),

    ("كان يرتدي جاكيت أسود",
     "شاهدته يلبس معطفاً داكن اللون",
     "agreement",
     "نفس الوصف بكلمات مختلفة"),

    ("خبّأ البضاعة تحت ملابسه",
     "أخذ منتجاً وخفّاه عن الأنظار",
     "agreement",
     "نفس الفعل بتعبيرات مختلفة"),
]

print("=" * 65)
print("اختبار Ollama Prompt — فرق المفهوم vs الكلمات")
print("=" * 65)

correct = 0
for a, b, expected, desc in TESTS:
    r = ollama_compare(a, b)
    ok = r["verdict"] == expected
    if ok:
        correct += 1
    status = "PASS" if ok else "FAIL"
    print(f"\n[{status}] متوقع={expected:15} | فعلي={r['verdict']:15} | score={r['score']:.2f}")
    print(f"  A: {a}")
    print(f"  B: {b}")
    print(f"  السبب: {r['reason']}")
    print(f"  ({desc})")

print(f"\n{'='*65}")
print(f"النتيجة: {correct}/{len(TESTS)} صح")
print(f"{'='*65}")
