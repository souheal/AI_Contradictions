"""
اختبار نموذج NLI على أمثلة شهادات شهود عربية
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# =============================================
# تحميل النموذج
# =============================================
MODEL_PATH = r"C:\Users\Owner\Desktop\ConsistencyAi\models\nli\final_mdeberta"
MAX_LENGTH = 256

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"تحميل النموذج من: {MODEL_PATH}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(device)
model.eval()
print("النموذج جاهز.\n")

# =============================================
# دالة التنبؤ
# =============================================
def predict(premise: str, hypothesis: str) -> dict:
    inputs = tokenizer(
        premise, hypothesis,
        return_tensors="pt",
        max_length=MAX_LENGTH,
        truncation=True,
        padding=True
    ).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    label_map = {0: "entailment", 1: "neutral", 2: "contradiction"}
    pred_id = probs.argmax().item()
    return {
        "label":         label_map[pred_id],
        "entailment":    round(probs[0].item(), 3),
        "neutral":       round(probs[1].item(), 3),
        "contradiction": round(probs[2].item(), 3),
    }

def show(premise, hypothesis, expected=None):
    r = predict(premise, hypothesis)
    icon = ""
    if expected:
        icon = "✓" if r["label"] == expected else "✗"
    print(f"  ش١: {premise}")
    print(f"  ش٢: {hypothesis}")
    print(f"  النتيجة: {r['label']}  {icon}")
    print(f"  (contradiction={r['contradiction']:.2f} | entailment={r['entailment']:.2f} | neutral={r['neutral']:.2f})")
    print()

# =============================================
# 1. تناقضات المظهر (Appearance)
# =============================================
print("=" * 55)
print("1. تناقضات المظهر")
print("=" * 55)

show("كان الرجل يرتدي معطفاً أسود",
     "كان الرجل يرتدي جاكيت رمادي",
     expected="contradiction")

show("كان الشخص طويل القامة",
     "كان الشخص قصير القامة",
     expected="contradiction")

show("لاحظت أن المشتبه به كان أصلع",
     "الرجل كان شعره كثيف وداكن",
     expected="contradiction")

show("كان يرتدي قميصاً أبيض",
     "كان يرتدي قميصاً أبيض اللون",
     expected="entailment")

# =============================================
# 2. تناقضات الوقت (Time)
# =============================================
print("=" * 55)
print("2. تناقضات الوقت")
print("=" * 55)

show("وصل المشتبه به الساعة الثامنة صباحاً",
     "رأيت الشخص حوالي الساعة الثانية عشرة ظهراً",
     expected="contradiction")

show("دخل الرجل المحل قبل العاشرة",
     "كان الوقت بعد منتصف النهار حين وصل",
     expected="contradiction")

show("حدثت الواقعة في الصباح الباكر",
     "كان الجو لا يزال مظلماً حين شاهدته",
     expected="entailment")

# =============================================
# 3. تناقضات المكان (Location)
# =============================================
print("=" * 55)
print("3. تناقضات المكان")
print("=" * 55)

show("دخل المشتبه به من الباب الأمامي",
     "لم يدخل أحد من الباب الأمامي",
     expected="contradiction")

show("فرّ الشخص باتجاه الشمال",
     "ركض المشتبه به نحو الجنوب",
     expected="contradiction")

show("كان الشخص يقف أمام المحل",
     "رأيته واقفاً عند مدخل المتجر",
     expected="entailment")

# =============================================
# 4. تناقضات العدد (Count)
# =============================================
print("=" * 55)
print("4. تناقضات العدد")
print("=" * 55)

show("كان معه شخص آخر، أي كانا اثنين",
     "رأيت ثلاثة أشخاص يدخلون معاً",
     expected="contradiction")

show("كان المشتبه به وحيداً",
     "لاحظت أن الرجل كان برفقة شخص آخر",
     expected="contradiction")

# =============================================
# 5. تناقضات الفعل (Action)
# =============================================
print("=" * 55)
print("5. تناقضات الفعل")
print("=" * 55)

show("أخذ الشخص المحفظة من الطاولة",
     "لم يلمس الرجل أي شيء على الطاولة",
     expected="contradiction")

show("سمعت صوت طلق ناري واحد",
     "سمعت إطلاق نار متعدد، أكثر من ثلاث مرات",
     expected="contradiction")

# =============================================
# 6. محايد (Neutral) — معلومات مختلفة لكن غير متناقضة
# =============================================
print("=" * 55)
print("6. محايد (لا تناقض ولا تأكيد)")
print("=" * 55)

show("وصل الشخص الساعة التاسعة",
     "جاء الرجل في حدود التاسعة مساءً",
     expected="neutral")

show("كان يرتدي معطفاً داكن اللون",
     "دخل المحل بسرعة",
     expected="neutral")

# =============================================
# 7. سيناريو كامل — ثلاثة شهود
# =============================================
print("=" * 55)
print("7. سيناريو كامل: حادثة سرقة")
print("=" * 55)

w1_claims = [
    "دخل رجل طويل يرتدي معطفاً أسود المحل",
    "كان وحيداً",
    "وصل الساعة التاسعة مساءً",
    "فرّ من الباب الخلفي",
]

w2_claims = [
    "الشخص كان قصيراً ويرتدي جاكيت رمادي",
    "كان معه شخص آخر",
    "رأيته حوالي العاشرة مساءً",
    "خرج من الباب الخلفي",
]

print("مقارنة شهادة ش١ مع ش٢:")
for c1, c2 in zip(w1_claims, w2_claims):
    r = predict(c1, c2)
    tag = "⚡ تناقض" if r["label"] == "contradiction" else ("✓ اتفاق" if r["label"] == "entailment" else "~ محايد")
    print(f"  {tag}  ({r['contradiction']:.2f})")
    print(f"    ش١: {c1}")
    print(f"    ش٢: {c2}")

print()

# =============================================
# 8. الوضع التفاعلي
# =============================================
print("=" * 55)
print("8. اختبار تفاعلي (اكتب 'خروج' للإنهاء)")
print("=" * 55)

while True:
    print()
    p = input("ش١ (premise): ").strip()
    if p in ("خروج", "exit", "quit", ""):
        break
    h = input("ش٢ (hypothesis): ").strip()
    if not h:
        break
    r = predict(p, h)
    print(f"\n  => {r['label']}")
    print(f"     contradiction={r['contradiction']:.2f} | entailment={r['entailment']:.2f} | neutral={r['neutral']:.2f}")
