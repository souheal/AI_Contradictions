# Arabic Multi-Witness Contradiction Analysis System
## نظام تحليل تناقضات شهادات الشهود بالعربية

نظام NLP متكامل يستقبل شهادات شهود متعددة باللغة العربية ويكشف التناقضات بينها تلقائياً، مع شرح مفصل لكل تناقض وتقييم لموثوقية كل شاهد.

---

## المشكلة التي يحلها هذا النظام

في القضايا الجنائية والقانونية، يُدلي عدة شهود بشهاداتهم حول نفس الحادثة. تحديد التناقضات بين هذه الشهادات يدوياً عملية بطيئة ومرهقة وعرضة للخطأ البشري. هذا النظام يؤتمت هذه العملية بالكامل.

---

## المتطلبات الأساسية

- Python 3.10 أو أحدث
- مفتاح Anthropic API (Claude)
- اتصال بالإنترنت (لتحميل النماذج أول مرة)
- ذاكرة RAM: 8 GB على الأقل (النماذج تحتاج ~4 GB)

---

## التثبيت

### 1. استنساخ المشروع

```bash
git clone <repo-url>
cd ConsistencyAi
```

### 2. إنشاء بيئة افتراضية

```bash
python -m venv venv

# على Windows
venv\Scripts\activate

# على Linux/Mac
source venv/bin/activate
```

### 3. تثبيت المكتبات

```bash
pip install -r requirements.txt
```

### 4. تثبيت نموذج NLI

```bash
python download_nli_model.py
```

هذا الأمر سيحمّل نموذج `mDeBERTa-v3-base-mnli-xnli` (~800 MB) مرة واحدة ويحفظه محلياً.

### 5. إعداد متغيرات البيئة

أنشئ ملف `.env` في جذر المشروع:

```env
ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxxxxxxxx
```

أو ضع المفتاح مباشرة في `config.py`.

---

## كيفية الاستخدام

### طريقة 1: عبر الواجهة (Streamlit)

```bash
streamlit run app.py
```

ثم افتح المتصفح على `http://localhost:8501` وأدخل الشهادات عبر الواجهة الرسومية.

### طريقة 2: تشغيل مباشر من سطر الأوامر

```bash
python run.py --input data/raw/my_case.json
```

### طريقة 3: استخدام Python مباشرة

```python
from src.pipeline import AnalysisPipeline

pipeline = AnalysisPipeline()

case = {
    "case_id": "case_01",
    "case_description": "حادثة سرقة في محل تجاري",
    "witnesses": [
        {
            "id": "w1",
            "name": "شاهد 1",
            "text": "رأيت رجلاً طويلاً يرتدي معطفاً أسود دخل المحل الساعة التاسعة"
        },
        {
            "id": "w2",
            "name": "شاهد 2",
            "text": "كان الشخص قصيراً ويرتدي جاكيت رمادي، وصل قبل العاشرة"
        }
    ]
}

report = pipeline.analyze(case)
print(report)
```

---

## صيغة المدخلات (JSON)

```json
{
  "case_id": "case_01",
  "case_description": "وصف مختصر للقضية (اختياري)",
  "witnesses": [
    {
      "id": "w1",
      "name": "اسم الشاهد (اختياري)",
      "text": "نص الشهادة الكاملة هنا..."
    },
    {
      "id": "w2",
      "name": "اسم الشاهد الثاني",
      "text": "نص الشهادة الثانية..."
    }
  ]
}
```

**ملاحظات:**
- يجب وجود شاهدين على الأقل
- لا يوجد حد أقصى لعدد الشهود
- النص يمكن أن يكون فصيحاً أو عامياً
- لا يلزم تنسيق مسبق للنص

---

## صيغة المخرجات

### التقرير الهيكلي (JSON)

```json
{
  "report_id": "RPT_001",
  "case_id": "case_01",
  "generated_at": "2026-05-03T10:30:00",
  "summary": {
    "total_witnesses": 3,
    "total_claims_extracted": 47,
    "total_contradictions": 12,
    "overall_consistency": 0.68
  },
  "witness_scores": [
    {
      "witness_id": "w1",
      "consistency_score": 0.82,
      "reliability_label": "موثوق",
      "contradictions": 4,
      "agreements": 18
    },
    {
      "witness_id": "w2",
      "consistency_score": 0.45,
      "reliability_label": "مشكوك فيه",
      "contradictions": 11,
      "agreements": 9
    }
  ],
  "outlier": {
    "witness_id": "w2",
    "reason": "أعلى معدل تناقض مع بقية الشهود"
  },
  "contradictions": [
    {
      "contradiction_id": "C001",
      "severity": "high",
      "dimension": "appearance",
      "witness_a": "w1",
      "witness_b": "w2",
      "claim_a": "كان يرتدي معطفا اسود",
      "claim_b": "كان يرتدي جاكيت رمادي",
      "explanation": "الشاهد الأول يصف اللون بأنه أسود بينما الشاهد الثاني يصفه بالرمادي",
      "confidence": 0.91
    }
  ]
}
```

### التقرير النصي (AI Summary)

النظام يولّد أيضاً تقريراً نصياً بالعربية بأسلوب قانوني رسمي يتضمن:
1. ملخص القضية
2. أبرز التناقضات المكتشفة
3. تقييم موثوقية كل شاهد
4. الشاهد الأكثر اختلافاً وسبب ذلك
5. التوصية النهائية

---

## كيف يعمل النظام (12 مرحلة)

```
Input → Preprocessing → Segmentation → Claim Extraction
→ 6Ws Structuring → Axis Classification → Claim Alignment
→ Contradiction Detection → Explainability
→ Aggregation → Outlier Detection → Report Generation
```

| المرحلة | الاسم | الوصف |
|---------|-------|-------|
| 1 | Input Layer | استقبال الشهادات بصيغة JSON |
| 2 | Arabic Preprocessing | إزالة التشكيل، توحيد الحروف، التنظيف |
| 3 | Sentence Segmentation | تقسيم كل شهادة إلى جمل منفصلة |
| 4 | Atomic Claim Extraction | استخراج الادعاءات الذرية عبر Claude API |
| 5 | 6Ws Structuring | تحويل كل ادعاء إلى بنية (من/ماذا/أين/متى) |
| 6 | Axis Classification | تصنيف كل ادعاء (مظهر/وقت/مكان/فعل...) |
| 7 | Claim Alignment ⭐ | ربط الادعاءات المتشابهة عبر الشهود |
| 8 | Contradiction Detection | كشف التناقض بـ NLI + قواعد منطقية |
| 9 | Explainability | شرح كل تناقض بالتفصيل |
| 10 | Aggregation & Scoring | حساب درجة موثوقية كل شاهد |
| 11 | Outlier Detection | تحديد الشاهد الأكثر اختلافاً |
| 12 | Report Generation | إنتاج التقرير النهائي |

---

## النماذج المستخدمة

| المهمة | النموذج |
|--------|---------|
| استخراج الادعاءات والتمثيل البنيوي | Claude API (claude-haiku-4-5) |
| التشابه الدلالي (Embeddings) | paraphrase-multilingual-mpnet-base-v2 |
| كشف التناقض الدلالي (NLI) | mDeBERTa-v3-base-mnli-xnli |
| التقرير النهائي | Claude API (claude-sonnet-4-6) |

---

## فئات التناقضات التي يكشفها النظام

| النوع | مثال |
|-------|-------|
| `attribute_conflict` | "أسود" مقابل "رمادي" |
| `negation_conflict` | "كان يحمل سلاحاً" مقابل "لم يكن يحمل شيئاً" |
| `time_conflict` | "الساعة التاسعة" مقابل "بعد العاشرة" |
| `location_conflict` | "أمام الباب" مقابل "خلف الطاولة" |
| `count_conflict` | "شخص واحد" مقابل "شخصان" |
| `sequence_conflict` | اختلاف في ترتيب الأحداث |
| `semantic_conflict` | تناقض دلالي غير مباشر |

---

## بنية الملفات

```
ConsistencyAi/
├── src/
│   ├── preprocessing/
│   │   ├── arabic_cleaner.py      # المعالجة الأولية للعربية
│   │   └── segmenter.py           # تقطيع الجمل
│   ├── extraction/
│   │   ├── claim_extractor.py     # استخراج الادعاءات (Claude)
│   │   └── structurer.py          # التمثيل البنيوي 6Ws
│   ├── classification/
│   │   └── axis_classifier.py     # تصنيف المحور
│   ├── alignment/
│   │   └── claim_aligner.py       # مطابقة الادعاءات
│   ├── contradiction/
│   │   ├── nli_detector.py        # كشف NLI
│   │   ├── rule_detector.py       # الكشف القاعدي
│   │   └── contradiction_engine.py
│   ├── explainability/
│   │   └── explainer.py           # شرح التناقضات
│   ├── aggregation/
│   │   ├── scorer.py              # تقييم الموثوقية
│   │   └── outlier.py             # كشف الشاهد المختلف
│   └── reporting/
│       └── report_generator.py    # التقرير النهائي
├── datasets/                       # بيانات التقييم
├── models/                         # النماذج المحمّلة محلياً
├── output/                         # التقارير الناتجة
├── tests/                          # اختبارات الوحدة
├── app.py                          # واجهة Streamlit
├── run.py                          # تشغيل من سطر الأوامر
├── config.py                       # الإعدادات والعتبات
├── download_nli_model.py           # تحميل نموذج NLI
└── requirements.txt
```

---

## الإعدادات (config.py)

```python
# عتبات كشف التناقض
ALIGNMENT_THRESHOLD = 0.75       # الحد الأدنى للتشابه لمقارنة ادعاءين
CONTRADICTION_THRESHOLD = 0.75   # فوقه = تناقض مؤكد
POSSIBLE_CONTRADICTION_THRESHOLD = 0.40  # فوقه = تناقض محتمل

# أوزان النموذج الهجين
NLI_WEIGHT = 0.5
RULES_WEIGHT = 0.5

# نموذج الـ Embeddings
EMBEDDING_MODEL = "paraphrase-multilingual-mpnet-base-v2"

# نماذج Claude
EXTRACTION_MODEL = "claude-haiku-4-5-20251001"   # سريع وأرخص
SUMMARY_MODEL = "claude-sonnet-4-6"              # أقوى للتقرير النهائي
```

---

## تشغيل الاختبارات

```bash
# اختبار كل المراحل
python -m pytest tests/ -v

# اختبار مرحلة محددة
python -m pytest tests/test_claim_extractor.py -v

# تقييم الأداء الكامل على dataset التقييم
python evaluation/evaluate.py
```

---

## مشاكل شائعة وحلولها

**مشكلة: `ANTHROPIC_API_KEY not found`**
```
تأكد من وضع المفتاح في ملف .env أو config.py
```

**مشكلة: بطء شديد عند أول تشغيل**
```
طبيعي — النموذجان (NLI + Embeddings) يُحمَّلان للذاكرة مرة واحدة
من الاستدعاء الثاني سيكون أسرع
```

**مشكلة: `OutOfMemoryError`**
```
قلل حجم الـ batch في config.py:
BATCH_SIZE = 8  # بدلاً من 32
```

**مشكلة: نتائج ضعيفة على النصوص العامية**
```
النظام مُحسَّن للفصحى. للعامية، ابدأ بزيادة:
ALIGNMENT_THRESHOLD = 0.65  # أكثر تساهلاً
```

---

## مثال كامل

**المدخل:**
```json
{
  "case_id": "theft_001",
  "case_description": "سرقة من محل تجاري",
  "witnesses": [
    {
      "id": "w1",
      "text": "رأيت رجلاً طويلاً يرتدي معطفاً أسود دخل المحل الساعة التاسعة صباحاً وكان وحيداً"
    },
    {
      "id": "w2",
      "text": "كان الشخص قصيراً ويرتدي جاكيت رمادي، وصل مع شخص آخر قبل العاشرة"
    },
    {
      "id": "w3",
      "text": "لاحظت رجلاً بمعطف داكن اللون دخل نحو التاسعة والنصف وكان بمفرده"
    }
  ]
}
```

**المخرج المتوقع:**
- **4 تناقضات مكتشفة:**
  - w1 ↔ w2: اختلاف في الطول (طويل vs قصير) — شدة: عالية
  - w1 ↔ w2: اختلاف في لون الملابس (أسود vs رمادي) — شدة: متوسطة
  - w1 ↔ w2: اختلاف في عدد الأشخاص (وحيد vs مع شخص آخر) — شدة: عالية
  - w1 ↔ w2: اختلاف في الوقت (9:00 vs قبل 10:00) — شدة: منخفضة
- **تقييم الموثوقية:**
  - w1: 0.82 — موثوق
  - w3: 0.78 — موثوق
  - w2: 0.31 — غير موثوق
- **الشاهد المختلف:** w2

---

## المتطلبات الأكاديمية

هذا مشروع تخرج. الـ dataset المستخدم للتقييم يحتوي على:
- 50 سيناريو جنائي
- 150 شهادة (3 لكل سيناريو)
- ~300 زوج مشروح (contradiction / no_contradiction)

مقاييس الأداء المُبلَّغ عنها في الورقة:
| المهمة | المقياس |
|--------|---------|
| كشف التناقض | F1-Score |
| تصنيف نوع التناقض | Accuracy |
| تحديد الشاهد المختلف | Accuracy |

---

## التقنيات المستخدمة

- **Python 3.10+**
- **Anthropic Claude API** — استخراج الادعاءات والتقرير النهائي
- **sentence-transformers** — التشابه الدلالي متعدد اللغات
- **HuggingFace Transformers** — نموذج NLI
- **CAMeL Tools** — معالجة النصوص العربية
- **Streamlit** — الواجهة التفاعلية
- **FastAPI** — REST API (اختياري)

---

*مشروع تخرج — تخصص الذكاء الاصطناعي / معالجة اللغات الطبيعية*
