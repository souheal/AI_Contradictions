"""
يبني dataset اختبار من NLI العربي
يفلتر الجمل المناسبة ويحولها لصيغة شهادات شهود
"""

import sys
import os
import json
import re
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "datasets", "prepared")
OUT_DIR  = os.path.join(BASE_DIR, "datasets")

# =============================================
# معايير الفلترة
# =============================================
MAX_PREMISE_LEN    = 120   # الجملة الأولى مش طويلة جداً
MAX_HYPOTHESIS_LEN = 80    # الجملة الثانية أقصر
MIN_LEN            = 10    # مش قصيرة جداً

# كلمات تدل على جمل عامة مش مناسبة
_SKIP_WORDS = {
    "فيلم", "ممثل", "مغني", "مخرج", "رواية", "كتاب", "جائزة", "أوسكار",
    "كونغرس", "رئيس", "انتخاب", "حزب", "دولة", "مدينة", "عاصمة", "جامعة",
    "بالإنجليزية", "ويكيبيديا", "مواليد", "وفاة", "مسلسل", "برنامج",
    "شركة", "مليون", "مليار", "دولار", "بورصة", "اقتصاد",
}

# كلمات تدل على جمل مناسبة (أفعال وأوصاف)
_GOOD_WORDS = {
    "ذهب", "جاء", "أخذ", "قال", "رأى", "كان", "دخل", "خرج", "ضرب",
    "ركض", "وقف", "جلس", "نام", "أكل", "شرب", "كتب", "قرأ", "فعل",
    "وصل", "غادر", "حمل", "رمى", "فتح", "أغلق", "صرخ", "بكى",
    "طويل", "قصير", "كبير", "صغير", "وحيد", "معه", "وحده",
    "سريع", "بطيء", "قريب", "بعيد", "أمام", "خلف", "يمين", "يسار",
    "لم", "ما", "لا", "ليس", "لن", "بدون",
}

def is_suitable(premise: str, hypothesis: str) -> bool:
    # فحص الطول
    if len(premise) > MAX_PREMISE_LEN or len(hypothesis) > MAX_HYPOTHESIS_LEN:
        return False
    if len(premise) < MIN_LEN or len(hypothesis) < MIN_LEN:
        return False

    combined = premise + " " + hypothesis

    # تشيل جمل المشاهير والسياسة
    for word in _SKIP_WORDS:
        if word in combined:
            return False

    # تبقّي جمل فيها أفعال وأوصاف
    has_good = any(word in combined for word in _GOOD_WORDS)
    if not has_good:
        return False

    # تشيل جمل فيها أرقام كثيرة (إحصاءات)
    numbers = re.findall(r'\d+', combined)
    if len(numbers) > 3:
        return False

    return True

def build_test_cases(df: pd.DataFrame, label: str, limit: int) -> list:
    filtered = df[df["label_text"] == label].copy()
    cases = []

    for _, row in filtered.iterrows():
        p = str(row["premise"]).strip()
        h = str(row["hypothesis"]).strip()

        if not is_suitable(p, h):
            continue

        cases.append({
            "case_id":      f"{label[:3].upper()}_{len(cases)+1:03d}",
            "witnesses": {
                "شاهد_1": p,
                "شاهد_2": h,
            },
            "expected":     label,
            "source":       "arabic_nli",
        })

        if len(cases) >= limit:
            break

    return cases

# =============================================
# بناء الـ Dataset
# =============================================
print("تحميل البيانات...")
df_test  = pd.read_csv(os.path.join(DATA_DIR, "nli_test.csv"))
df_train = pd.read_csv(os.path.join(DATA_DIR, "nli_train.csv"))
df_all   = pd.concat([df_test, df_train], ignore_index=True)

print(f"إجمالي الصفوف: {len(df_all)}")

print("\nفلترة واختيار الحالات...")
contradictions = build_test_cases(df_all, "contradiction", limit=50)
neutrals       = build_test_cases(df_all, "neutral",       limit=25)
entailments    = build_test_cases(df_all, "entailment",    limit=25)

dataset = {
    "meta": {
        "total":         len(contradictions) + len(neutrals) + len(entailments),
        "contradiction": len(contradictions),
        "neutral":       len(neutrals),
        "entailment":    len(entailments),
        "source":        "arabic_nli_26lang filtered",
    },
    "cases": contradictions + neutrals + entailments,
}

out_path = os.path.join(OUT_DIR, "test_dataset.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(dataset, f, ensure_ascii=False, indent=2)

print(f"\nالنتيجة:")
print(f"  contradiction: {len(contradictions)}")
print(f"  neutral:       {len(neutrals)}")
print(f"  entailment:    {len(entailments)}")
print(f"  المجموع:       {dataset['meta']['total']}")
print(f"\nمحفوظ في: {out_path}")

# عرض عينة
print("\n── عينة من الحالات ──")
for case in contradictions[:3]:
    print(f"\n[{case['case_id']}]")
    print(f"  شاهد_1: {case['witnesses']['شاهد_1']}")
    print(f"  شاهد_2: {case['witnesses']['شاهد_2']}")
    print(f"  expected: {case['expected']}")
