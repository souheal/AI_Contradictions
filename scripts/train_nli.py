"""
تدريب نموذج NLI للعربية — mDeBERTa-v3
التحسينات: mDeBERTa، best checkpoint، epochs أكثر، class weights
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from sklearn.metrics import classification_report, f1_score, accuracy_score

# =============================================
# الإعدادات
# =============================================
_LOCAL_MDEBERTA = r"C:\Users\Owner\Desktop\ConsistencyAi\models\cache\mdeberta"
MODEL_NAME  = _LOCAL_MDEBERTA if os.path.exists(_LOCAL_MDEBERTA) else "microsoft/mdeberta-v3-base"
DATA_DIR    = r"C:\Users\Owner\Desktop\ConsistencyAi\datasets\cleaned"
OUTPUT_DIR  = r"C:\Users\Owner\Desktop\ConsistencyAi\models\nli"
MAX_LENGTH  = 256
BATCH_SIZE  = 8        # أصغر بسبب mDeBERTa disentangled attention
GRAD_ACCUM  = 8        # effective batch = 64
EPOCHS      = 6
LEARNING_RATE = 2e-5
SEED        = 42

LABEL2ID = {"entailment": 0, "neutral": 1, "contradiction": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================
# فحص GPU
# =============================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# =============================================
# تحميل البيانات
# =============================================
print("\nتحميل البيانات...")
train_df = pd.read_csv(f"{DATA_DIR}/nli_train_clean.csv", encoding="utf-8-sig")
val_df   = pd.read_csv(f"{DATA_DIR}/nli_val_clean.csv",   encoding="utf-8-sig")
test_df  = pd.read_csv(f"{DATA_DIR}/nli_test_clean.csv",  encoding="utf-8-sig")

for df in [train_df, val_df, test_df]:
    df["label_id"] = df["label_text"].map(LABEL2ID)

print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")
print(f"توزيع Train:\n{train_df['label_text'].value_counts().to_string()}")

# =============================================
# تحسين 4: Class Weights لمعالجة عدم التوازن
# =============================================
label_counts = train_df["label_text"].value_counts()
total = len(train_df)
class_weights = torch.tensor([
    total / (3 * label_counts["entailment"]),
    total / (3 * label_counts["neutral"]),
    total / (3 * label_counts["contradiction"])
], dtype=torch.float).to(device)

print(f"\nClass Weights:")
print(f"  entailment:    {class_weights[0]:.3f}")
print(f"  neutral:       {class_weights[1]:.3f}")
print(f"  contradiction: {class_weights[2]:.3f}")

# =============================================
# Dataset Class
# =============================================
class NLIDataset(Dataset):
    def __init__(self, df, tokenizer, max_length):
        self.premises   = df["premise"].tolist()
        self.hypotheses = df["hypothesis"].tolist()
        self.labels     = df["label_id"].tolist()
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.premises[idx],
            self.hypotheses[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        item = {
            "input_ids":      encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long)
        }
        # mDeBERTa يستخدم token_type_ids
        if "token_type_ids" in encoding:
            item["token_type_ids"] = encoding["token_type_ids"].squeeze()
        return item

# =============================================
# Trainer مخصص يستخدم Class Weights
# =============================================
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fn = nn.CrossEntropyLoss(weight=class_weights)
        loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss

# =============================================
# تحميل النموذج والـ Tokenizer
# =============================================
print(f"\nتحميل النموذج: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    id2label=ID2LABEL,
    label2id=LABEL2ID
)
print(f"عدد المعاملات: {model.num_parameters() / 1e6:.1f}M")

# =============================================
# بناء الـ Datasets
# =============================================
train_dataset = NLIDataset(train_df, tokenizer, MAX_LENGTH)
val_dataset   = NLIDataset(val_df,   tokenizer, MAX_LENGTH)
test_dataset  = NLIDataset(test_df,  tokenizer, MAX_LENGTH)

# =============================================
# دالة التقييم
# =============================================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy":         accuracy_score(labels, preds),
        "f1_macro":         f1_score(labels, preds, average="macro"),
        "f1_contradiction": f1_score(labels, preds, average=None)[2]
    }

# =============================================
# إعدادات التدريب
# =============================================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,

    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,

    learning_rate=LEARNING_RATE,
    warmup_ratio=0.15,
    weight_decay=0.01,
    lr_scheduler_type="cosine",
    label_smoothing_factor=0.1,

    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_f1_macro",
    greater_is_better=True,

    fp16=True,
    dataloader_num_workers=0,
    group_by_length=True,

    logging_dir=f"{OUTPUT_DIR}/logs",
    logging_steps=200,
    report_to="none",

    seed=SEED
)

# =============================================
# التدريب
# =============================================
trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
    callbacks=[]
)

print("\n" + "=" * 50)
print("بدء التدريب المحسّن...")
print(f"Epochs: {EPOCHS} | LR: {LEARNING_RATE} | MAX_LEN: {MAX_LENGTH}")
print("=" * 50)
trainer.train()

# =============================================
# التقييم النهائي على Test
# =============================================
print("\n" + "=" * 50)
print("التقييم على Test Set")
print("=" * 50)
results = trainer.evaluate(test_dataset)
print(f"Accuracy:         {results['eval_accuracy']:.4f}")
print(f"F1 Macro:         {results['eval_f1_macro']:.4f}")
print(f"F1 Contradiction: {results['eval_f1_contradiction']:.4f}")

predictions = trainer.predict(test_dataset)
preds  = np.argmax(predictions.predictions, axis=-1)
labels = predictions.label_ids
print("\nClassification Report:")
print(classification_report(labels, preds, target_names=["entailment", "neutral", "contradiction"]))

# =============================================
# حفظ النموذج
# =============================================
final_path = f"{OUTPUT_DIR}/final_mdeberta"
model.save_pretrained(final_path)
tokenizer.save_pretrained(final_path)
print(f"\nالنموذج محفوظ في: {final_path}")

# =============================================
# اختبار سريع
# =============================================
print("\n" + "=" * 50)
print("اختبار سريع")
print("=" * 50)

def predict_nli(premise, hypothesis):
    inputs = tokenizer(
        premise, hypothesis,
        return_tensors="pt",
        max_length=MAX_LENGTH,
        truncation=True,
        padding=True
    ).to(device)
    model.to(device)
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=-1)[0]
    pred_id = probs.argmax().item()
    return {
        "prediction":    ID2LABEL[pred_id],
        "entailment":    round(probs[0].item(), 3),
        "neutral":       round(probs[1].item(), 3),
        "contradiction": round(probs[2].item(), 3)
    }

tests = [
    ("كان الرجل يرتدي معطفاً أسود",       "كان الرجل يرتدي جاكيت رمادي"),
    ("وصل الشخص الساعة التاسعة",           "جاء الرجل في حدود التاسعة مساءً"),
    ("دخل المشتبه به من الباب الأمامي",    "لم يدخل أحد من الباب الأمامي"),
    ("كان الرجل طويل القامة",              "كان الشخص قصيراً"),
]

for p, h in tests:
    r = predict_nli(p, h)
    print(f"\nP: {p}")
    print(f"H: {h}")
    print(f"=> {r['prediction']} (contradiction={r['contradiction']:.2f}, entailment={r['entailment']:.2f})")
