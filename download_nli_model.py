"""
تحميل نموذج NLI: joeddav/xlm-roberta-large-xnli
شغّل هذا الملف مرة واحدة فقط
"""
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID   = "joeddav/xlm-roberta-large-xnli"
SAVE_PATH  = os.path.join(os.path.dirname(__file__), "models", "cache", "xlm_nli")

os.makedirs(SAVE_PATH, exist_ok=True)

print("=" * 50)
print("تحميل نموذج NLI...")
print(f"الموديل : {MODEL_ID}")
print(f"المسار  : {SAVE_PATH}")
print("الحجم   : ~1.1 GB — انتظر حتى يكتمل")
print("=" * 50)

print("\n[1/2] تحميل Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
tokenizer.save_pretrained(SAVE_PATH)
print("✓ Tokenizer جاهز")

print("\n[2/2] تحميل Model...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
model.save_pretrained(SAVE_PATH)
print("✓ Model جاهز")

print("\n" + "=" * 50)
print("تم التحميل بنجاح!")
print(f"المسار: {SAVE_PATH}")
print("=" * 50)
