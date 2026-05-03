# Arabic Multi-Witness Contradiction Analysis System
## خطة المشروع الكاملة — مشروع التخرج

---

## 1. نظرة عامة على النظام

### المشكلة
في القضايا الجنائية والقانونية، يُدلي عدة شهود بشهاداتهم حول نفس الحادثة. تحديد التناقضات بين هذه الشهادات يدوياً عملية بطيئة وعرضة للخطأ البشري.

### الحل
نظام NLP متكامل يستقبل شهادات متعددة باللغة العربية، ويكتشف التناقضات بينها، ويشرحها، ويحدد الشاهد الأكثر اختلافاً عن الباقين.

### المدخلات
- نصوص شهادات شهود باللغة العربية (مكتوبة أو محوّلة من صوت)
- عدد الشهود: 2 إلى N

### المخرجات
- قائمة التناقضات مع الشرح
- تقييم موثوقية كل شاهد
- تحديد الشاهد الأكثر اختلافاً
- تقرير نهائي مقروء

---

## 2. البنية المعمارية الكاملة (12 مرحلة)

```
Input → Preprocessing → Segmentation → Claim Extraction
→ 6Ws Structuring → Axis Classification → Claim Alignment
→ Contradiction Detection → Explainability
→ Aggregation → Outlier Detection → Report Generation
```

---

## المرحلة 1: إدخال البيانات (Input Layer)

### التنسيق المقبول
```json
{
  "case_id": "case_01",
  "case_description": "حادثة سرقة في محل تجاري",
  "witnesses": [
    {
      "id": "w1",
      "name": "شاهد 1",
      "text": "رأيت رجلاً طويلاً يرتدي معطفاً أسود دخل المحل الساعة التاسعة..."
    },
    {
      "id": "w2",
      "name": "شاهد 2",
      "text": "كان الشخص قصيراً ويرتدي جاكيت رمادي، وصل قبل العاشرة..."
    },
    {
      "id": "w3",
      "name": "شاهد 3",
      "text": "لاحظت رجلاً بمعطف داكن اللون دخل نحو التاسعة والنصف..."
    }
  ]
}
```

### الملاحظات
- النص قادم مباشرة أو عبر Speech-to-Text
- لا يُفترض أي تنسيق مسبق للنص
- الحقل `case_description` اختياري يساعد النموذج على الفهم

---

## المرحلة 2: المعالجة الأولية للعربية (Arabic Preprocessing)

### العمليات المطلوبة بالترتيب

```python
# 1. إزالة التشكيل
text = remove_diacritics(text)

# 2. توحيد الحروف
text = normalize_alef(text)      # أ إ آ ٱ → ا
text = normalize_teh_marbuta(text)  # ة → ه (اختياري حسب السياق)
text = normalize_yeh(text)       # ى → ي

# 3. إزالة التكرار الزائد
text = remove_repeated_chars(text)  # "جميييل" → "جميل"

# 4. تنظيف المسافات والرموز
text = clean_punctuation(text)

# 5. الحفاظ على العناصر المهمة (لا تُزال)
# - أدوات النفي: لا، لم، لن، ليس، ما، غير، بدون
# - الأرقام: ١٢٣ أو 123
# - كلمات الوقت: الساعة، صباحاً، مساءً، قبل، بعد
# - الألوان: أسود، أبيض، أحمر...
```

### المكتبة المستخدمة
- **CAMeL Tools** — أفضل مكتبة عربية لهذه العمليات
- احتياطياً: **PyArabic** أو **Farasa**

### مثال
```
قبل: "رَأَيْتُ رَجُلاً طَوِيْلاً يَرْتَدِي مِعْطَفاً أَسْوَدَ"
بعد: "رايت رجلا طويلا يرتدي معطفا اسود"
```

---

## المرحلة 3: تقطيع الشهادة (Sentence Segmentation)

### الهدف
تقسيم النص الكامل إلى جمل منفصلة.

### الأسلوب
```python
# قواعد التقسيم للعربية:
separators = [
  r'[.،؟!]',           # علامات الترقيم
  r'\bثم\b',           # حروف العطف الدالة على التسلسل
  r'\bبعدها\b',
  r'\bفجأة\b',
  r'\bوفي نفس الوقت\b'
]
```

### مثال
```
النص: "دخل الرجل المحل. كان يرتدي معطفاً أسود. ثم اتجه نحو الصندوق."

الجمل:
- "دخل الرجل المحل"
- "كان يرتدي معطفا اسودا"  
- "ثم اتجه نحو الصندوق"
```

---

## المرحلة 4: استخراج الادعاءات الذرية (Atomic Claim Extraction)

### الهدف
تحويل كل جملة إلى واحد أو أكثر من الادعاءات الذرية (Atomic Claims).
الادعاء الذري = جملة تحتوي على فكرة واحدة فقط.

### الأسلوب: LLM (Claude API)

```python
CLAIM_EXTRACTION_PROMPT = """
أنت محلل نصوص قانونية. مهمتك استخراج الادعاءات الذرية من نص الشهادة.

قواعد مهمة:
- كل ادعاء يجب أن يحتوي على فكرة واحدة فقط
- حافظ على المعنى الأصلي تماماً
- حافظ على النفي إن وُجد
- لا تُضف أي معلومات غير موجودة في النص

النص: {sentence}

أخرج النتيجة بصيغة JSON فقط:
{
  "claims": [
    "الادعاء الأول",
    "الادعاء الثاني"
  ]
}
"""
```

### مثال
```
الجملة: "دخل الرجل الطويل المحل ولبس قبعة سوداء وكان وحيداً"

الادعاءات:
- "دخل الرجل المحل"
- "الرجل طويل القامة"
- "كان يرتدي قبعة سوداء"
- "كان الرجل وحيداً"
```

---

## المرحلة 5: التمثيل البنيوي (6Ws Structuring)

### الهدف
تحويل كل ادعاء إلى بنية منظمة قابلة للمقارنة الآلية.

### الـ Slots المستخدمة

| Slot | الوصف | مثال |
|------|-------|-------|
| who | الفاعل | "الرجل"، "المشتبه به" |
| action | الفعل/السلوك | "دخل"، "يرتدي"، "فرّ" |
| object | المفعول به | "المحل"، "القبعة" |
| attribute | الصفة | "طويل"، "أسود"، "سريع" |
| where | المكان | "أمام الباب"، "خلف الطاولة" |
| when | الوقت | "الساعة 9"، "صباحاً" |

### الأسلوب: LLM

```python
STRUCTURING_PROMPT = """
حوّل الادعاء التالي إلى بنية JSON منظمة.
ضع null في أي حقل غير مذكور في النص.
لا تخترع معلومات.

الادعاء: {claim}

الصيغة المطلوبة:
{
  "original_text": "النص الأصلي",
  "negated": false,
  "slots": {
    "who": null,
    "action": null,
    "object": null,
    "attribute": null,
    "where": null,
    "when": null
  }
}
"""
```

### مثال
```json
{
  "original_text": "كان يرتدي معطفا اسود",
  "negated": false,
  "slots": {
    "who": "الرجل",
    "action": "يرتدي",
    "object": "معطف",
    "attribute": "اسود",
    "where": null,
    "when": null
  }
}
```

---

## المرحلة 6: تصنيف المحور (Axis Classification)

### الهدف
تصنيف كل ادعاء إلى فئة لتجعل المقارنة ذكية (نقارن appearance مع appearance فقط).

### الفئات

| الفئة | الوصف | أمثلة |
|-------|-------|-------|
| `appearance` | الوصف الجسدي | الطول، اللون، الملابس |
| `time` | الوقت | الساعة، قبل/بعد |
| `location` | المكان | أين كان، أين ذهب |
| `action` | الأفعال | دخل، فرّ، أخذ |
| `object` | الأشياء | سلاح، سيارة، حقيبة |
| `identity` | هوية الشخص | اسمه، عدده، جنسه |
| `sequence` | ترتيب الأحداث | ماذا حدث أولاً |

### الأسلوب: LLM أو Zero-shot classification

```python
AXIS_PROMPT = """
صنّف الادعاء التالي إلى إحدى الفئات:
appearance, time, location, action, object, identity, sequence

الادعاء: {claim}
أجب بكلمة واحدة فقط.
"""
```

---

## المرحلة 7: مطابقة الادعاءات (Claim Alignment) ⭐ المرحلة الحرجة

### الهدف
إيجاد أزواج الادعاءات عبر الشهود التي تتحدث عن **نفس الجانب** من الحادثة.

### لماذا هذه المرحلة مهمة؟
```
w1: "كان الرجل يرتدي طاقية"
w2: "لاحظت ان المشتبه به لم يكن يضع شيئا على راسه"
```
هذان ادعاءان متناقضان لكن بصياغة مختلفة تماماً — النظام يجب أن يربطهما أولاً.

### الخوارزمية

```python
def align_claims(claims_w1, claims_w2, threshold=0.75):
    """
    الخطوة 1: فلترة مسبقة بالمحور
    - قارن فقط الادعاءات من نفس الفئة (appearance مع appearance)
    
    الخطوة 2: حساب التشابه الدلالي
    - استخدم multilingual sentence embeddings
    - احسب cosine similarity
    
    الخطوة 3: المطابقة
    - إذا similarity > threshold → زوج مرشح للمقارنة
    - إذا similarity < 0.3 → ادعاءات مستقلة (لا تقارن)
    """
    aligned_pairs = []
    
    for claim_a in claims_w1:
        for claim_b in claims_w2:
            # فلترة بالمحور أولاً
            if claim_a['axis'] != claim_b['axis']:
                continue
            
            # حساب التشابه
            sim = cosine_similarity(
                embed(claim_a['text']), 
                embed(claim_b['text'])
            )
            
            if sim >= threshold:
                aligned_pairs.append({
                    'claim_a': claim_a,
                    'claim_b': claim_b,
                    'similarity': sim
                })
    
    return aligned_pairs
```

### النموذج المستخدم للـ Embeddings
- **`paraphrase-multilingual-mpnet-base-v2`** (sentence-transformers)
- يدعم العربية بشكل جيد
- مجاني ويعمل محلياً

---

## المرحلة 8: كشف التناقض (Contradiction Detection)

### بنية هجينة: NLI + Rules

#### الجزء أ: النموذج الدلالي (NLI)

```python
# النموذج المستخدم
MODEL = "mDeBERTa-v3-base-mnli-xnli"  # يدعم العربية

def check_nli(claim_a, claim_b):
    """
    المخرجات:
    - entailment (0-1): الادعاء ب يدعم الادعاء أ
    - neutral (0-1): لا علاقة واضحة
    - contradiction (0-1): تناقض دلالي
    """
    result = nli_model(claim_a['text'], claim_b['text'])
    return result
```

#### الجزء ب: الفحص المنطقي (Rule-based)

```python
def check_rules(claim_a, claim_b):
    score = 0.0
    reason = []
    
    # قاعدة 1: تناقض النفي
    if claim_a['negated'] != claim_b['negated']:
        if slots_match(claim_a, claim_b, ['action', 'object']):
            score = 1.0
            reason.append("تناقض في النفي: أحدهما ينفي ما يثبته الآخر")
    
    # قاعدة 2: تناقض الوصف (لون/حجم)
    if claim_a['axis'] == 'appearance':
        attr_a = claim_a['slots']['attribute']
        attr_b = claim_b['slots']['attribute']
        if attr_a and attr_b and attr_a != attr_b:
            if are_mutually_exclusive(attr_a, attr_b):
                score = 0.95
                reason.append(f"تناقض في الوصف: '{attr_a}' مقابل '{attr_b}'")
    
    # قاعدة 3: تناقض الوقت
    if claim_a['axis'] == 'time':
        time_a = extract_time(claim_a['slots']['when'])
        time_b = extract_time(claim_b['slots']['when'])
        if time_a and time_b and abs(time_a - time_b) > 30:  # فرق 30 دقيقة
            score = 0.85
            reason.append(f"تناقض في الوقت: {time_a} مقابل {time_b}")
    
    # قاعدة 4: تناقض العدد
    num_a = extract_number(claim_a['text'])
    num_b = extract_number(claim_b['text'])
    if num_a and num_b and num_a != num_b:
        score = 0.90
        reason.append(f"تناقض في العدد: {num_a} مقابل {num_b}")
    
    return {'score': score, 'reasons': reason}
```

#### الدمج النهائي

```python
def detect_contradiction(claim_a, claim_b):
    nli_result = check_nli(claim_a, claim_b)
    rule_result = check_rules(claim_a, claim_b)
    
    # الأوزان
    final_score = (nli_result['contradiction'] * 0.5) + (rule_result['score'] * 0.5)
    
    # الحكم
    if final_score >= 0.75:
        verdict = "contradiction"
    elif final_score >= 0.40:
        verdict = "possible_contradiction"
    else:
        verdict = "no_contradiction"
    
    return {
        'verdict': verdict,
        'confidence': round(final_score, 2),
        'nli_score': nli_result,
        'rule_reasons': rule_result['reasons']
    }
```

---

## المرحلة 9: طبقة الشرح (Explainability Layer)

### الهدف
لكل تناقض مكتشف، اشرح بدقة ما هو التناقض وأين يكمن.

### بنية المخرج

```json
{
  "contradiction_id": "C001",
  "witness_a": "w1",
  "witness_b": "w2",
  "claim_a": {
    "text": "كان يرتدي معطفا اسود",
    "source_sentence": "الجملة الأصلية من شهادة w1"
  },
  "claim_b": {
    "text": "كان يرتدي جاكيت رمادي",
    "source_sentence": "الجملة الأصلية من شهادة w2"
  },
  "dimension": "appearance",
  "conflicting_slot": "attribute",
  "value_a": "اسود",
  "value_b": "رمادي",
  "explanation": "الشاهد الأول يصف اللون بأنه أسود بينما الشاهد الثاني يصفه بالرمادي",
  "contradiction_type": "attribute_conflict",
  "confidence": 0.91,
  "severity": "high"
}
```

### أنواع التناقضات

| النوع | الوصف |
|-------|-------|
| `negation_conflict` | أحدهم ينفي ما يثبته الآخر |
| `attribute_conflict` | اختلاف في الوصف (لون، حجم، شكل) |
| `time_conflict` | اختلاف في الوقت |
| `location_conflict` | اختلاف في المكان |
| `count_conflict` | اختلاف في العدد |
| `sequence_conflict` | اختلاف في ترتيب الأحداث |
| `semantic_conflict` | تناقض دلالي غير مباشر |

---

## المرحلة 10: التجميع والتقييم (Aggregation & Scoring)

### حساب درجة الاتساق لكل شاهد

```python
def calculate_consistency_score(witness_id, all_contradictions, all_agreements):
    
    # التناقضات التي يكون فيها هذا الشاهد طرفاً
    witness_contradictions = [
        c for c in all_contradictions 
        if witness_id in [c['witness_a'], c['witness_b']]
    ]
    
    # الاتفاقات
    witness_agreements = [
        a for a in all_agreements
        if witness_id in [a['witness_a'], a['witness_b']]
    ]
    
    total = len(witness_contradictions) + len(witness_agreements)
    if total == 0:
        return 1.0  # لا مقارنات كافية
    
    contradiction_rate = len(witness_contradictions) / total
    consistency_score = 1.0 - contradiction_rate
    
    return {
        'witness_id': witness_id,
        'total_comparisons': total,
        'contradictions': len(witness_contradictions),
        'agreements': len(witness_agreements),
        'consistency_score': round(consistency_score, 2),
        'reliability_label': get_label(consistency_score)
    }

def get_label(score):
    if score >= 0.80: return "موثوق"
    if score >= 0.60: return "متوسط الموثوقية"
    if score >= 0.40: return "مشكوك فيه"
    return "غير موثوق"
```

### مصفوفة التناقضات

```
         w1    w2    w3
w1       -     3     1
w2       3     -     2
w3       1     2     -
```
(الأرقام = عدد التناقضات بين كل زوج)

---

## المرحلة 11: كشف الشاهد المختلف (Outlier Detection)

```python
def detect_outlier_witness(witnesses_scores):
    """
    الشاهد الأكثر اختلافاً هو الذي:
    1. لديه أعلى عدد تناقضات
    2. أدنى نسبة اتفاق مع الآخرين
    3. أدنى consistency_score
    """
    
    # ترتيب الشهود من الأكثر إلى الأقل اتساقاً
    ranked = sorted(witnesses_scores, key=lambda x: x['consistency_score'])
    
    outlier = ranked[0]  # الأدنى اتساقاً
    
    # هل الفرق كبير بما يكفي؟
    second_score = ranked[1]['consistency_score']
    gap = second_score - outlier['consistency_score']
    
    return {
        'outlier_witness': outlier['witness_id'],
        'consistency_score': outlier['consistency_score'],
        'gap_from_next': round(gap, 2),
        'is_significant': gap > 0.20,
        'ranked_witnesses': ranked
    }
```

---

## المرحلة 12: التقرير النهائي (Final Report Generation)

### الجزء أ: التقرير البنيوي (JSON)

```json
{
  "report_id": "RPT_001",
  "case_id": "case_01",
  "generated_at": "2026-04-04T10:30:00",
  "summary": {
    "total_witnesses": 3,
    "total_claims_extracted": 47,
    "total_pairs_compared": 89,
    "total_contradictions": 12,
    "total_agreements": 45,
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
      "explanation": "..."
    }
  ]
}
```

### الجزء ب: التلخيص بالذكاء الاصطناعي (AI Summary)

```python
SUMMARY_PROMPT = """
أنت خبير تحليل قانوني. بناءً على التقرير التالي، اكتب تقريراً نهائياً واضحاً.

بيانات التقرير:
{report_json}

اكتب التقرير بالصيغة التالية:
1. ملخص القضية
2. أبرز التناقضات المكتشفة
3. تقييم موثوقية كل شاهد
4. الشاهد الأكثر اختلافاً وسبب ذلك
5. التوصية النهائية

اكتب بأسلوب قانوني رسمي واضح.
"""
```

---

## 3. مجموعة البيانات (Dataset Strategy)

### المشكلة
لا توجد datasets عامة لشهادات شهود عربية مع تناقضات مشروحة.

### الحل: بناء dataset اصطناعية

#### الخطوة 1: سيناريوهات
اكتب 30-50 سيناريو جنائي بسيط (سرقة، حادث مرور، شجار)

#### الخطوة 2: توليد الشهادات
لكل سيناريو:
- 3 شهادات: 2 متوافقتان + 1 فيها تناقضات مقصودة
- يمكن استخدام Claude لتوليد الشهادات

#### الخطوة 3: التشريح (Annotation)
لكل زوج من الادعاءات المتناقضة:
```json
{
  "claim_a": "...",
  "claim_b": "...",
  "label": "contradiction",
  "type": "attribute_conflict",
  "dimension": "appearance"
}
```

#### الحجم المستهدف
- 50 سيناريو
- 150 شهادة (3 لكل سيناريو)
- ~300 زوج مشروح (contradiction + no_contradiction)

---

## 4. التقييم (Evaluation)

### مقاييس الأداء

```
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1-Score  = 2 * (P * R) / (P + R)
```

### ما تقيسه

| المهمة | المقياس |
|--------|---------|
| كشف التناقض | F1-Score |
| تصنيف النوع | Accuracy |
| تحديد الشاهد المختلف | Accuracy |
| جودة الشرح | Human Evaluation (1-5) |

### baseline للمقارنة
- **Baseline 1:** Simple keyword matching
- **Baseline 2:** NLI فقط بدون rules
- **النظام الكامل:** NLI + Rules + Alignment

---

## 5. المكدس التقني (Tech Stack)

### المكتبات الأساسية

```
النواة:
- Python 3.10+
- anthropic (Claude API) — للـ 6Ws وAI Summary
- sentence-transformers — للـ embeddings
- transformers — لنموذج NLI

العربية:
- camel-tools — المعالجة الأولية
- pyarabic — احتياطي

الخادم:
- FastAPI — REST API
- pydantic — التحقق من البيانات

الواجهة (اختياري):
- Streamlit — أسرع وأبسط لـ demo
```

### النماذج المستخدمة

| المهمة | النموذج |
|--------|---------|
| Claim Extraction & 6Ws | Claude API (claude-haiku-4-5 للسرعة) |
| Embeddings | paraphrase-multilingual-mpnet-base-v2 |
| NLI | mDeBERTa-v3-base-mnli-xnli |
| AI Summary | Claude API (claude-sonnet-4-6) |

---

## 6. بنية المشروع (Project Structure)

```
ConsistencyAi/
├── data/
│   ├── raw/                    # الشهادات الخام
│   ├── processed/              # بعد المعالجة
│   └── dataset/                # dataset التقييم
│       ├── scenarios/
│       ├── testimonies/
│       └── annotations.json
│
├── src/
│   ├── preprocessing/
│   │   ├── arabic_cleaner.py   # المرحلة 2
│   │   └── segmenter.py        # المرحلة 3
│   │
│   ├── extraction/
│   │   ├── claim_extractor.py  # المرحلة 4
│   │   └── structurer.py       # المرحلة 5
│   │
│   ├── classification/
│   │   └── axis_classifier.py  # المرحلة 6
│   │
│   ├── alignment/
│   │   └── claim_aligner.py    # المرحلة 7
│   │
│   ├── contradiction/
│   │   ├── nli_detector.py     # المرحلة 8 - جزء NLI
│   │   ├── rule_detector.py    # المرحلة 8 - جزء Rules
│   │   └── contradiction_engine.py  # الدمج
│   │
│   ├── explainability/
│   │   └── explainer.py        # المرحلة 9
│   │
│   ├── aggregation/
│   │   ├── scorer.py           # المرحلة 10
│   │   └── outlier.py          # المرحلة 11
│   │
│   └── reporting/
│       └── report_generator.py # المرحلة 12
│
├── api/
│   └── main.py                 # FastAPI endpoints
│
├── evaluation/
│   ├── evaluate.py
│   └── metrics.py
│
├── notebooks/
│   └── demo.ipynb
│
├── tests/
│   └── test_*.py
│
├── config.py                   # API keys, thresholds
├── requirements.txt
└── README.md
```

---

## 7. خطة التنفيذ (Implementation Roadmap)

### الأسبوع 1-2: الأساسيات
- [ ] إعداد البيئة والمكتبات
- [ ] تنفيذ المرحلة 2 (Preprocessing)
- [ ] تنفيذ المرحلة 3 (Segmentation)
- [ ] اختبار على نصوص عربية بسيطة

### الأسبوع 3-4: الاستخراج
- [ ] تنفيذ المرحلة 4 (Claim Extraction) عبر Claude API
- [ ] تنفيذ المرحلة 5 (6Ws Structuring)
- [ ] تنفيذ المرحلة 6 (Axis Classification)
- [ ] بناء 10 سيناريوهات تجريبية

### الأسبوع 5-6: المطابقة والكشف
- [ ] تنفيذ المرحلة 7 (Claim Alignment)
- [ ] تنفيذ المرحلة 8 (Contradiction Detection)
- [ ] ضبط الـ thresholds

### الأسبوع 7: الشرح والتقارير
- [ ] تنفيذ المرحلة 9 (Explainability)
- [ ] تنفيذ المرحلة 10-11 (Aggregation + Outlier)
- [ ] تنفيذ المرحلة 12 (Report Generation)

### الأسبوع 8: Dataset والتقييم
- [ ] بناء dataset التقييم (50 سيناريو)
- [ ] تشغيل التقييم الكامل
- [ ] مقارنة مع baselines

### الأسبوع 9: التوثيق والعرض
- [ ] واجهة Streamlit للـ demo
- [ ] كتابة التقرير الأكاديمي
- [ ] تحضير العرض التقديمي

---

## 8. المخاطر والحلول

| الخطر | الاحتمال | الحل |
|-------|----------|------|
| Claude API مكلفة | متوسط | استخدم claude-haiku للمهام البسيطة، sonnet للتلخيص فقط |
| نموذج NLI ضعيف على العربية | عالٍ | اعتمد على الـ rules أكثر + LLM fallback |
| صعوبة Claim Alignment | متوسط | ابدأ بـ threshold عالٍ (0.80) وخفضه تدريجياً |
| Dataset صغير | منخفض | 50 سيناريو كافٍ لمشروع تخرج |
| تعقيد العربية اللهجية | متوسط | ركز على الفصحى أولاً، اذكر اللهجات كعمل مستقبلي |

---

## 9. الإضافات الاختيارية (Bonus Features)

هذه إضافات إن أردت رفع مستوى المشروع:

1. **دعم الصوت:** ربط Whisper API لتحويل الصوت → نص
2. **Timeline Visualization:** رسم جدول زمني للأحداث حسب كل شاهد
3. **Confidence Intervals:** نطاقات الثقة لكل تناقض
4. **Multi-language:** دعم إنجليزي جانب العربي

---

## 10. نقاط البيع الأكاديمية (Selling Points)

عند عرض المشروع أمام اللجنة:

1. **المشكلة حقيقية:** تحليل شهادات الشهود مشكلة قائمة في القضاء العربي
2. **الحل هجين:** لا تعتمد على نموذج واحد — NLI + Rules + LLM
3. **الشرح مهم:** النظام لا يقول "في تناقض" فقط، بل يشرح أين ولماذا
4. **تقييم موضوعي:** dataset مشروح + مقاييس واضحة
5. **Arabic-first:** معالجة أولية متخصصة للعربية

---

*آخر تحديث: أبريل 2026*
