# ConsistencyAi — نظام كشف التناقض بين شهادات الشهود

<div dir="rtl">

نظام ذكاء اصطناعي متكامل لتحليل شهادات الشهود باللغة العربية واكتشاف التناقضات تلقائياً، مُصمَّم لدعم التحقيقات الجنائية والإجراءات القضائية.

</div>

---

## Overview

**ConsistencyAi** is an NLP-based system that automatically detects contradictions across multiple Arabic witness testimonies. It extracts atomic claims, aligns them across witnesses, applies hybrid NLI + symbolic reasoning, scores contradictions, and identifies the outlier witness — all with full Arabic language support including dialects.

---

## Features

- **Atomic Claim Extraction** — Break each testimony into single, verifiable facts
- **Hybrid Contradiction Detection** — Combines NLI (mDeBERTa / XLM-RoBERTa) with symbolic rules
- **Witness Reliability Scoring** — موثوق / متوسط / مشكوك فيه / غير موثوق
- **Outlier Detection** — Identifies which witness deviates most from the consensus
- **4-Hop LLM Reasoning** — Optional Ollama integration (Qwen2.5:7b) for deep analysis
- **Arabic NER** — Entity extraction with AraBERT / AraElectra (v2)
- **Arabic Speech Recognition** — Whisper-based ASR with Syrian dialect → MSA translation
- **Two Interfaces** — Tkinter GUI (`app.py`) and FastAPI REST server (`api.py`)
- **Structured Reports** — JSON + human-readable Arabic text reports

---

## Project Structure

```
ConsistencyAi/
├── app.py                        # Tkinter GUI (Arabic interface)
├── api.py                        # FastAPI REST server
├── config.py                     # Thresholds & central configuration
├── requirements.txt              # Python dependencies
│
├── src/                          # Core pipeline modules
│   ├── claim_extractor.py        # Extract atomic claims from testimonies
│   ├── claim_schema.py           # Attribute schema & structural comparator
│   ├── claim_aligner.py          # Align claims across witnesses
│   ├── contradiction_engine.py   # Main hybrid detection engine
│   ├── nli_detector.py           # NLI-based inference
│   ├── llm_analyzer.py           # Ollama 4-hop reasoning
│   └── report_generator.py       # Report builder (text + JSON)
│
├── scripts/                      # Training & evaluation utilities
│   ├── train_nli.py              # Fine-tune mDeBERTa on Arabic NLI
│   ├── evaluate.py               # Evaluate against ground truth
│   ├── prepare_datasets.py       # Data preprocessing & splits
│   ├── gen_cases.py              # Synthetic test case generation
│   └── clean_nli_data.py         # NLI data dedup & format cleanup
│
├── model2/                       # Case summarizer module
│   └── case_summarizer.py
│
├── v2/                           # Version 2 — Arabic NER experiments
│   ├── ArabicNER/                # ArabINER package (IOB sequence labeling)
│   ├── contradiction_detection.ipynb
│   ├── training_curves.png
│   └── evaluation_results.png
│
├── tests/                        # Unit tests
│   ├── test_claim_extractor.py
│   ├── test_claim_schema.py
│   ├── test_pipeline.py
│   └── ...
│
└── datasets/                     # Evaluation benchmarks (small files only)
    ├── contradiction_dataset.json
    └── witness_test_cases.json
```

---

## Installation

```bash
git clone https://github.com/<your-username>/ConsistencyAi.git
cd ConsistencyAi
pip install -r requirements.txt
```

### Download NLI Model

```bash
python download_nli_model.py
```

> **Optional — LLM Analysis:** Install [Ollama](https://ollama.com) and pull the model:
> ```bash
> ollama pull qwen2.5:7b
> ```

---

## Usage

### GUI (Tkinter)

```bash
python app.py
```

Add witness names and statements, then click **تحليل** to run the full pipeline. Results show color-coded contradictions (red = high, orange = medium, yellow = low) and witness reliability scores.

### REST API (FastAPI)

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/health` | Server status |
| `POST` | `/analyze` | Analyze witness testimonies (LLM + NER) |
| `POST` | `/summarize` | Generate AI case summary |
| `POST` | `/translate` | Syrian dialect → MSA translation |
| `POST` | `/asr/transcribe` | Audio → Arabic text (Whisper) |
| `GET`  | `/asr/jobs/{job_id}` | Check background job status |

Full API examples are in `Senior Ai.postman_collection.json`.

---

## Pipeline

```
Input Testimonies (Arabic)
        ↓
Preprocessing & Normalization (diacritics, char normalization)
        ↓
Claim Extraction (atomic facts per witness)
        ↓
Cross-Witness Claim Alignment (semantic similarity)
        ↓
Contradiction Detection (NLI + Symbolic Rules)
        ↓
Outlier Detection (consensus-based scoring)
        ↓
Report Generation (JSON + Arabic text)
```

---

## Configuration (`config.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `OLLAMA_MODEL` | `qwen2.5:7b` | LLM model for reasoning hops |
| `FINAL_AGREEMENT_THRESHOLD` | `0.80` | Min score for agreement |
| `FINAL_CONTRADICTION_THRESHOLD` | `0.45` | Confirmed contradiction cutoff |
| `FINAL_POSSIBLE_THRESHOLD` | `0.38` | Possible contradiction range |
| `ALIGNMENT_THRESHOLD` | `0.75` | Semantic claim alignment threshold |

**Reliability Labels:**

| Score Range | Arabic Label | English |
|-------------|-------------|---------|
| 0.80 – 1.00 | موثوق | Reliable |
| 0.60 – 0.80 | متوسط الموثوقية | Moderate |
| 0.40 – 0.60 | مشكوك فيه | Questionable |
| 0.00 – 0.40 | غير موثوق | Unreliable |

**Severity Levels:** عالي (≥0.85) · متوسط (≥0.60) · منخفض (<0.60)

---

## Contradiction Types Detected

| Type | Example |
|------|---------|
| Appearance | "طويل" vs "قصير" — height conflict |
| Object | "كان يحمل حقيبة" vs "لم يحمل شيئاً" |
| Payment | "دفع" vs "لم يدفع" |
| Movement | "دخل" vs "خرج" |
| Time | "الساعة التاسعة" vs "بعد العاشرة" |
| Count | "وحيداً" vs "مع شخص آخر" |
| Location | "أمام الباب" vs "خلف الطاولة" |

---

## v2 — Arabic NER Experiments

The `v2/` directory contains experimental work for entity-level contradiction detection:

- **ArabicNER** — Fine-tuning AraBERT on NER with IOB tagging (ArabINER package)
- **Wojood** — Nested NER dataset variant
- **contradiction_detection.ipynb** — NLI experiments, training curves, evaluation plots
- **best_nli_model / best_araelectra_model** — Fine-tuned checkpoint configs

> Note: Large model binary files (`.bin`, `.safetensors`, `.pt`) are excluded from the repo via `.gitignore`. Download them separately.

---

## Training

### Fine-tune NLI Model

```bash
python scripts/train_nli.py
```

### Evaluate System

```bash
python scripts/evaluate.py
```

### Generate Synthetic Test Cases

```bash
python scripts/gen_cases.py
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Contradiction NLI | mDeBERTa-v3-base-mnli-xnli, XLM-RoBERTa |
| Sentence Embeddings | sentence-transformers (multilingual) |
| Arabic NER (v2) | AraBERT, AraElectra |
| LLM Reasoning | Ollama — Qwen2.5:7b |
| ASR | OpenAI Whisper |
| GUI | Tkinter |
| REST API | FastAPI + Uvicorn |
| Training | PyTorch + HuggingFace Transformers |

---

## Example Input / Output

**Input:**
```json
{
  "witnesses": [
    { "id": "w1", "text": "رأيت رجلاً طويلاً بمعطف أسود دخل الساعة التاسعة وكان وحيداً" },
    { "id": "w2", "text": "كان الشخص قصيراً بجاكيت رمادي، وصل مع شخص آخر قبل العاشرة" },
    { "id": "w3", "text": "لاحظت رجلاً بملابس داكنة دخل نحو التاسعة والنصف وكان بمفرده" }
  ]
}
```

**Output (summary):**
```
التناقضات المكتشفة: 4
- w1 ↔ w2: طول (طويل vs قصير) — شدة: عالية ✗
- w1 ↔ w2: لون الملابس (أسود vs رمادي) — شدة: متوسطة ✗
- w1 ↔ w2: عدد الأشخاص (وحيد vs مع آخر) — شدة: عالية ✗
- w1 ↔ w2: الوقت (9:00 vs قبل 10:00) — شدة: منخفضة ✗

الشاهد المختلف: w2 (غير موثوق — 0.31)
```

---

## License

Graduation project — all rights reserved.

---

<div dir="rtl">

## الفريق

مشروع تخرج — تخصص الذكاء الاصطناعي / معالجة اللغات الطبيعية

</div>
