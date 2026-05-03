"""
الخطوة 2: تنظيف البيانات وتجهيزها للتدريب
المخرج: ملفات CSV نظيفة جاهزة للـ fine-tuning
"""
import pandas as pd
import os
import json

OUTPUT_DIR = r'C:\Users\Owner\Desktop\ConsistencyAi\datasets\prepared'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# الجزء 1: NLI Dataset
# ============================================================
print("=" * 60)
print("معالجة NLI Dataset")
print("=" * 60)

nli = pd.read_csv(
    r'C:\Users\Owner\Desktop\ConsistencyAi\datasets\arabic_nli_26lang_raw_combined.csv',
    encoding='cp1256'
)

print(f"الحجم الأصلي: {nli.shape}")

# --- التنظيف ---

# 1. احتفظ فقط بالأعمدة العربية واللي نحتاجها
nli = nli[['premise', 'hypothesis', 'label']].copy()

# 2. احذف الصفوف التي فيها label غير صالح (200.0 و NaN)
before = len(nli)
nli = nli[nli['label'].isin([0.0, 1.0, 2.0])]
print(f"حُذف {before - len(nli)} صف بـ label غير صالح")

# 3. احذف الصفوف التي فيها نص فارغ
before = len(nli)
nli = nli.dropna(subset=['premise', 'hypothesis', 'label'])
nli = nli[nli['premise'].str.strip() != '']
nli = nli[nli['hypothesis'].str.strip() != '']
print(f"حُذف {before - len(nli)} صف فارغ")

# 4. تحويل اللابل لـ int وإضافة اسم نصي
nli['label'] = nli['label'].astype(int)
label_map = {0: 'entailment', 1: 'neutral', 2: 'contradiction'}
nli['label_text'] = nli['label'].map(label_map)

# 5. إزالة التكرارات
before = len(nli)
nli = nli.drop_duplicates(subset=['premise', 'hypothesis'])
print(f"حُذف {before - len(nli)} صف مكرر")

# --- إحصائيات نهائية ---
print(f"\nالحجم النهائي: {nli.shape}")
print(f"توزيع اللابلات:")
print(nli['label_text'].value_counts().to_string())
print(f"\nعينة:")
print(nli[['premise', 'hypothesis', 'label_text']].head(3).to_string())

# --- تقسيم train/val/test ---
from sklearn.model_selection import train_test_split

train_nli, temp = train_test_split(nli, test_size=0.2, random_state=42, stratify=nli['label'])
val_nli, test_nli = train_test_split(temp, test_size=0.5, random_state=42, stratify=temp['label'])

print(f"\nتقسيم NLI:")
print(f"  Train:      {len(train_nli):,} صف")
print(f"  Validation: {len(val_nli):,} صف")
print(f"  Test:       {len(test_nli):,} صف")

# --- حفظ ---
train_nli.to_csv(f'{OUTPUT_DIR}/nli_train.csv', index=False, encoding='utf-8-sig')
val_nli.to_csv(f'{OUTPUT_DIR}/nli_val.csv',   index=False, encoding='utf-8-sig')
test_nli.to_csv(f'{OUTPUT_DIR}/nli_test.csv', index=False, encoding='utf-8-sig')
print(f"\n✅ NLI محفوظ في: {OUTPUT_DIR}")

# ============================================================
# الجزء 2: STS Datasets
# ============================================================
print()
print("=" * 60)
print("معالجة STS Datasets")
print("=" * 60)

def clean_sts(df, name):
    print(f"\n[{name}] الحجم الأصلي: {df.shape}")

    # 1. احذف الصفوف الفارغة
    before = len(df)
    df = df.dropna(subset=['sentence1', 'sentence2', 'similarity_score'])
    df = df[df['sentence1'].str.strip() != '']
    df = df[df['sentence2'].str.strip() != '']
    print(f"  حُذف {before - len(df)} صف فارغ")

    # 2. احذف الـ scores غير الصالحة (مثل -1 في test)
    before = len(df)
    df = df[df['similarity_score'] >= 0]
    df = df[df['similarity_score'] <= 5]
    print(f"  حُذف {before - len(df)} صف بـ score خارج النطاق")

    # 3. تطبيع الـ score من [0,5] إلى [0,1] (مطلوب للتدريب)
    df['score_normalized'] = df['similarity_score'] / 5.0

    # 4. إزالة التكرارات
    before = len(df)
    df = df.drop_duplicates(subset=['sentence1', 'sentence2'])
    print(f"  حُذف {before - len(df)} صف مكرر")

    print(f"  الحجم النهائي: {len(df):,} صف")
    print(f"  Score range: {df['similarity_score'].min():.2f} - {df['similarity_score'].max():.2f}")
    return df

sts_train = clean_sts(pd.read_excel(
    r'C:\Users\Owner\Desktop\ConsistencyAi\datasets\sts3train.xlsx'), 'Train')
sts_val   = clean_sts(pd.read_excel(
    r'C:\Users\Owner\Desktop\ConsistencyAi\datasets\sts1validation.xlsx'), 'Validation')
sts_test  = clean_sts(pd.read_excel(
    r'C:\Users\Owner\Desktop\ConsistencyAi\datasets\sts2test.xlsx'), 'Test')

# حفظ
sts_train.to_csv(f'{OUTPUT_DIR}/sts_train.csv', index=False, encoding='utf-8-sig')
sts_val.to_csv(f'{OUTPUT_DIR}/sts_val.csv',     index=False, encoding='utf-8-sig')
sts_test.to_csv(f'{OUTPUT_DIR}/sts_test.csv',   index=False, encoding='utf-8-sig')
print(f"\n✅ STS محفوظ في: {OUTPUT_DIR}")

# ============================================================
# ملخص نهائي
# ============================================================
print()
print("=" * 60)
print("ملخص ما تم تجهيزه")
print("=" * 60)

summary = {
    "NLI": {
        "train": len(train_nli),
        "val":   len(val_nli),
        "test":  len(test_nli),
        "labels": nli['label_text'].value_counts().to_dict(),
        "encoding_used": "cp1256 → utf-8-sig (للحفظ)"
    },
    "STS": {
        "train": len(sts_train),
        "val":   len(sts_val),
        "test":  len(sts_test),
        "score_range": "0.0 - 5.0 (normalized: 0.0 - 1.0)"
    }
}

with open(f'{OUTPUT_DIR}/dataset_summary.json', 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print(json.dumps(summary, ensure_ascii=False, indent=2))
print()
print("الملفات الجاهزة للتدريب:")
for f in os.listdir(OUTPUT_DIR):
    path = os.path.join(OUTPUT_DIR, f)
    size_mb = os.path.getsize(path) / 1024 / 1024
    print(f"  {f}: {size_mb:.1f} MB")
