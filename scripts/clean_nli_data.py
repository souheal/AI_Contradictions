"""
فحص وتنظيف NLI Dataset من أخطاء الترجمة
المخرج: نسخة نظيفة محسّنة للتدريب
"""
import pandas as pd
import re
import os

DATA_DIR   = r"C:\Users\Owner\Desktop\ConsistencyAi\datasets\prepared"
OUTPUT_DIR = r"C:\Users\Owner\Desktop\ConsistencyAi\datasets\cleaned"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================
# تحميل البيانات
# =============================================
print("تحميل البيانات...")
train = pd.read_csv(f"{DATA_DIR}/nli_train.csv", encoding="utf-8-sig")
val   = pd.read_csv(f"{DATA_DIR}/nli_val.csv",   encoding="utf-8-sig")
test  = pd.read_csv(f"{DATA_DIR}/nli_test.csv",  encoding="utf-8-sig")

print(f"Train: {len(train):,} | Val: {len(val):,} | Test: {len(test):,}")

# =============================================
# دوال الفحص
# =============================================

def has_arabic(text):
    """هل النص يحتوي على عربي كافٍ؟"""
    if not isinstance(text, str):
        return False
    arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06ff')
    return arabic_chars >= 3

def arabic_ratio(text):
    """نسبة الحروف العربية من إجمالي النص"""
    if not isinstance(text, str) or len(text.strip()) == 0:
        return 0.0
    arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06ff')
    total_letters = sum(1 for c in text if c.isalpha())
    return arabic_chars / total_letters if total_letters > 0 else 0.0

def has_english_words(text):
    """هل النص يحتوي على كلمات إنجليزية كثيرة؟ (ترجمة ناقصة)"""
    if not isinstance(text, str):
        return False
    english_words = re.findall(r'\b[a-zA-Z]{3,}\b', text)
    total_words   = len(text.split())
    if total_words == 0:
        return False
    # إذا أكثر من 30% من الكلمات إنجليزية → ترجمة ناقصة
    return len(english_words) / total_words > 0.30

def is_too_short(text, min_chars=5):
    """هل النص قصير جداً؟"""
    return not isinstance(text, str) or len(text.strip()) < min_chars

def is_identical(premise, hypothesis):
    """هل الـ premise والـ hypothesis متطابقان؟ (خطأ واضح)"""
    if not isinstance(premise, str) or not isinstance(hypothesis, str):
        return False
    return premise.strip() == hypothesis.strip()

# =============================================
# تطبيق الفحص على الـ DataFrame
# =============================================

def analyze_and_clean(df, split_name):
    print(f"\n{'='*55}")
    print(f"فحص: {split_name}  ({len(df):,} صف)")
    print(f"{'='*55}")

    issues = {}

    # فحص 1: نص بدون عربي
    no_arabic_p = ~df["premise"].apply(has_arabic)
    no_arabic_h = ~df["hypothesis"].apply(has_arabic)
    issues["بدون عربي (premise)"]    = no_arabic_p.sum()
    issues["بدون عربي (hypothesis)"] = no_arabic_h.sum()

    # فحص 2: نسبة عربي منخفضة (ترجمة ناقصة)
    low_arabic_p = df["premise"].apply(arabic_ratio) < 0.50
    low_arabic_h = df["hypothesis"].apply(arabic_ratio) < 0.50
    issues["عربي < 50% (premise)"]    = low_arabic_p.sum()
    issues["عربي < 50% (hypothesis)"] = low_arabic_h.sum()

    # فحص 3: كلمات إنجليزية كثيرة
    eng_p = df["premise"].apply(has_english_words)
    eng_h = df["hypothesis"].apply(has_english_words)
    issues["إنجليزي كثير (premise)"]    = eng_p.sum()
    issues["إنجليزي كثير (hypothesis)"] = eng_h.sum()

    # فحص 4: نص قصير جداً
    short_p = df["premise"].apply(is_too_short)
    short_h = df["hypothesis"].apply(is_too_short)
    issues["قصير جداً (premise)"]    = short_p.sum()
    issues["قصير جداً (hypothesis)"] = short_h.sum()

    # فحص 5: premise = hypothesis
    identical = df.apply(lambda r: is_identical(r["premise"], r["hypothesis"]), axis=1)
    issues["premise = hypothesis"] = identical.sum()

    # طباعة النتائج
    print(f"\n{'المشكلة':<35} {'العدد':>8} {'النسبة':>8}")
    print("-" * 55)
    total_issues = 0
    for issue, count in issues.items():
        pct = count / len(df) * 100
        flag = " ⚠️" if count > 100 else ""
        print(f"{issue:<35} {count:>8,} {pct:>7.2f}%{flag}")
        total_issues += count
    print("-" * 55)

    # عينات من كل مشكلة
    print("\n--- عينات من أخطاء الترجمة ---")
    bad_mask = eng_p | eng_h | low_arabic_p | low_arabic_h
    bad_examples = df[bad_mask].head(5)
    if len(bad_examples) > 0:
        for _, row in bad_examples.iterrows():
            print(f"  P: {str(row['premise'])[:70]}")
            print(f"  H: {str(row['hypothesis'])[:70]}")
            print(f"  L: {row['label_text']}")
            print()
    else:
        print("  لا توجد أمثلة واضحة ✅")

    # =============================================
    # التنظيف
    # =============================================
    before = len(df)

    # احذف الصفوف المشكلة
    mask_keep = (
        df["premise"].apply(has_arabic) &
        df["hypothesis"].apply(has_arabic) &
        ~df["premise"].apply(is_too_short) &
        ~df["hypothesis"].apply(is_too_short) &
        ~df.apply(lambda r: is_identical(r["premise"], r["hypothesis"]), axis=1) &
        (df["premise"].apply(arabic_ratio)   >= 0.40) &
        (df["hypothesis"].apply(arabic_ratio) >= 0.40)
    )

    df_clean = df[mask_keep].copy()
    removed  = before - len(df_clean)

    print(f"\nالتنظيف:")
    print(f"  قبل:  {before:,}")
    print(f"  حُذف: {removed:,} ({removed/before*100:.2f}%)")
    print(f"  بعد:  {len(df_clean):,}")
    print(f"\nتوزيع اللابلات بعد التنظيف:")
    print(df_clean["label_text"].value_counts().to_string())

    return df_clean

# =============================================
# تطبيق على كل الـ splits
# =============================================
train_clean = analyze_and_clean(train, "Train")
val_clean   = analyze_and_clean(val,   "Validation")
test_clean  = analyze_and_clean(test,  "Test")

# =============================================
# حفظ النسخ النظيفة
# =============================================
train_clean.to_csv(f"{OUTPUT_DIR}/nli_train_clean.csv", index=False, encoding="utf-8-sig")
val_clean.to_csv(f"{OUTPUT_DIR}/nli_val_clean.csv",     index=False, encoding="utf-8-sig")
test_clean.to_csv(f"{OUTPUT_DIR}/nli_test_clean.csv",   index=False, encoding="utf-8-sig")

# =============================================
# ملخص نهائي
# =============================================
print(f"\n{'='*55}")
print("ملخص التنظيف الكلي")
print(f"{'='*55}")
orig  = len(train)  + len(val)  + len(test)
clean = len(train_clean) + len(val_clean) + len(test_clean)
print(f"قبل التنظيف:  {orig:,}")
print(f"بعد التنظيف: {clean:,}")
print(f"محذوف:        {orig-clean:,} ({(orig-clean)/orig*100:.2f}%)")
print(f"\n✅ الملفات النظيفة في: {OUTPUT_DIR}")
print("\nالخطوة التالية: شغّل train_nli.py بعد ما يخلص تحميل النموذج")
