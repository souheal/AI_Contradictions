"""
ConsistencyAi - REST API (Model 1: Contradiction Detection + Model 3: Translation)
تشغيل: uvicorn api:app --host 0.0.0.0 --port 8000 --reload
"""

import re
import subprocess
import tempfile
import threading
import sys
import pickle
from collections import namedtuple
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np
import pandas as pd
import torch
import imageio_ffmpeg
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from peft import PeftModel
from pydantic import BaseModel, Field
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from src.contradiction_engine import analyze_case
from src.llm_analyzer import llm_analyze
from model2.case_summarizer import generate_case_summary

sys.path.insert(0, r"C:\Users\Owner\Desktop\TheLastTimeIsNow\ArabicNER")
from arabiner.utils.helpers import load_checkpoint
from arabiner.utils.data import get_dataloaders, text2segments

_NER_MODEL_PATH = r"C:\Users\Owner\Desktop\TheLastTimeIsNow\ArabicNER-Wojood_local"
_ner_tagger = None
_ner_tag_vocab = None
_ner_train_config = None


def _load_ner_model():
    global _ner_tagger, _ner_tag_vocab, _ner_train_config
    if _ner_tagger is None:
        _orig = torch.cuda.is_available
        torch.cuda.is_available = lambda: False
        try:
            _ner_tagger, _ner_tag_vocab, _ner_train_config = load_checkpoint(_NER_MODEL_PATH)
        finally:
            torch.cuda.is_available = _orig

# ─────────────────────────────────────────────
# Lazy singleton for translation model
# ─────────────────────────────────────────────
_translation_model = None
_translation_tokenizer = None
_translation_device = None

_SHAMI_MODEL_NAME = "Omartificial-Intelligence-Space/SHAMI-MT-2MSA"
_SHAMI_MAX_INPUT_TOKENS = 384
_SHAMI_MAX_NEW_TOKENS = 96
_SHAMI_GENERATION_CONFIG = {
    "num_beams": 4,
    "early_stopping": True,
    "repetition_penalty": 3.5,
    "no_repeat_ngram_size": 4,
    "length_penalty": 0.3,
    "renormalize_logits": True,
}


def _load_translation_model():
    global _translation_model, _translation_tokenizer, _translation_device
    if _translation_model is None:
        import os
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        _translation_device = "cuda" if torch.cuda.is_available() else "cpu"
        hf_cache = os.path.join(
            os.path.expanduser("~"), ".cache", "huggingface", "hub",
            "models--Omartificial-Intelligence-Space--SHAMI-MT-2MSA", "snapshots"
        )
        snapshots = sorted(os.listdir(hf_cache))
        local_path = os.path.join(hf_cache, snapshots[-1])
        _translation_tokenizer = AutoTokenizer.from_pretrained(local_path, use_fast=False)
        _translation_model = AutoModelForSeq2SeqLM.from_pretrained(local_path).to(_translation_device)
        _translation_model.eval()


def _clean_repetition(text: str) -> str:
    text = " ".join(text.split())
    parts = re.split(r'([.!??])', text)
    sentences = []
    current = ""
    for part in parts:
        current += part
        if part in [".", "!", "?", "؟"]:
            sentence = current.strip()
            if sentence and sentence not in sentences:
                sentences.append(sentence)
            current = ""
    if current.strip() and current.strip() not in sentences:
        sentences.append(current.strip())
    return " ".join(sentences).strip()


def _split_long_text(text: str, max_chars: int = 500) -> List[str]:
    text = " ".join(str(text).split())
    if not text:
        return []
    parts = re.split(r'(?<=[.!??])\s+', text)
    chunks = []
    current = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        candidate = f"{current} {part}".strip() if current else part
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = part
    if current:
        chunks.append(current)
    return chunks


def _translate_chunk(text: str) -> str:
    with torch.inference_mode():
        prompt = f"\n{text.strip()}"
        inputs = _translation_tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=_SHAMI_MAX_INPUT_TOKENS,
        ).to(_translation_device)
        outputs = _translation_model.generate(
            **inputs,
            max_new_tokens=_SHAMI_MAX_NEW_TOKENS,
            **_SHAMI_GENERATION_CONFIG,
        )
        result = _translation_tokenizer.decode(outputs[0], skip_special_tokens=True)
        return _clean_repetition(result)


def _syrian_to_msa(text: str) -> str:
    chunks = _split_long_text(text)
    if not chunks:
        return ""
    translated = [_translate_chunk(c) for c in chunks]
    return _clean_repetition(" ".join(c for c in translated if c))

# ─────────────────────────────────────────────
# تهيئة التطبيق
# ─────────────────────────────────────────────
app = FastAPI(
    title="ConsistencyAi API",
    description="نظام كشف التناقضات بين شهادات الشهود باللغة العربية",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

class SanitizeJsonMiddleware(BaseHTTPMiddleware):
    """يزيل control characters من body الـ JSON قبل ما Pydantic يقرأها."""
    async def dispatch(self, request: Request, call_next):
        ct = request.headers.get("content-type", "")
        if "application/json" in ct:
            raw = await request.body()
            cleaned = re.sub(rb'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', b' ', raw)
            if cleaned != raw:
                async def new_receive():
                    return {"type": "http.request", "body": cleaned, "more_body": False}
                request = Request(request.scope, new_receive, request._send)
        return await call_next(request)


app.add_middleware(SanitizeJsonMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# موديلات الطلب والاستجابة
# ─────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    witnesses: Dict[str, str] = Field(
        ...,
        description="قاموس يحتوي اسم الشاهد كمفتاح ونص شهادته كقيمة",
        example={
            "شاهد 1": "كان يرتدي قميصاً أسود وخرج من الباب الشمالي الساعة العاشرة صباحاً",
            "شاهد 2": "كان يرتدي قميصاً أبيض وخرج من الباب الجنوبي",
        },
    )


class SummaryResult(BaseModel):
    total_witnesses: int
    total_claims: int
    total_pairs: int
    contradictions: int
    possible: int
    agreements: int


class OutlierResult(BaseModel):
    witness_id: Optional[str] = None
    is_significant: bool
    consistency_score: Optional[float] = None
    gap_from_next: Optional[float] = None


class ClaimInfo(BaseModel):
    text: str
    axis: Optional[str] = None


class ContradictionItem(BaseModel):
    witness_a: str
    witness_b: str
    axis: str
    claim_a: ClaimInfo
    claim_b: ClaimInfo
    final: Dict[str, Any]
    rule: Dict[str, Any]


class AgreementItem(BaseModel):
    witness_a: str
    witness_b: str
    axis: str
    claim_a: ClaimInfo
    claim_b: ClaimInfo


class AnalyzeResponse(BaseModel):
    summary: SummaryResult
    outlier: OutlierResult
    contradictions: List[ContradictionItem]
    possible: List[ContradictionItem]
    agreements: List[AgreementItem]


class VictimInfo(BaseModel):
    full_name: Optional[str] = None
    injury_description: Optional[str] = None
    statements: Optional[str] = None


class EvidenceInfo(BaseModel):
    description: Optional[str] = None
    text_content: Optional[str] = None


class SuspectInfo(BaseModel):
    full_name: Optional[str] = None
    charges: Optional[str] = None
    statements: Optional[str] = None


class SummarizeRequest(BaseModel):
    witnesses: Dict[str, str] = Field(
        ...,
        description="قاموس يحتوي اسم الشاهد كمفتاح ونص شهادته كقيمة",
        example={
            "شاهد 1": "كان يرتدي قميصاً أسود وخرج من الباب الشمالي",
            "شاهد 2": "كان يرتدي قميصاً أبيض وخرج من الباب الجنوبي",
        },
    )
    victims: Optional[List[VictimInfo]] = Field(default=None, description="معلومات الضحايا")
    forensic_summary: Optional[str] = Field(default=None, description="ملخص تقرير الطبيب الشرعي")
    evidence: Optional[List[EvidenceInfo]] = Field(default=None, description="الأدلة النصية")
    suspects: Optional[List[SuspectInfo]] = Field(default=None, description="المشتبه بهم")


class SummarizeResponse(BaseModel):
    summary: str
    contradictions_count: int
    agreements_count: int
    outlier_witness: str


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────
@app.get("/health", tags=["System"])
def health():
    """التحقق من أن الخادم يعمل."""
    return {"status": "ok", "model": "ConsistencyAi v1.0"}


def _contradiction_analyze(req: AnalyzeRequest):
    if len(req.witnesses) < 2:
        raise HTTPException(
            status_code=400,
            detail="يجب إدخال شاهدين على الأقل",
        )

    try:
        report = llm_analyze(req.witnesses)
        if report is None:
            print("[API] LLM unavailable — falling back to symbolic engine")
            report = analyze_case(req.witnesses, debug=False)

        for key in ("contradictions", "possible", "agreements"):
            for item in report.get(key, []):
                item.get("final", {}).pop("final_score", None)
                item.get("rule", {}).pop("score", None)
        report.get("outlier", {}).pop("consistency_score", None)
        report.get("outlier", {}).pop("gap_from_next", None)
        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _run_ner(text: str) -> dict:
    """يشغّل NER على نص ويرجع كيانات مجمّعة حسب النوع."""
    from collections import defaultdict
    _load_ner_model()
    _orig = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    try:
        dataset, token_vocab = text2segments(text)
        vocab_nt = namedtuple("Vocab", ["tags", "tokens"])
        vocab = vocab_nt(tokens=token_vocab, tags=_ner_tag_vocab)
        dataloader = get_dataloaders(
            (dataset,),
            vocab,
            _ner_train_config.data_config,
            batch_size=32,
            shuffle=(False,),
        )[0]
        segments = _ner_tagger.infer(dataloader)
    finally:
        torch.cuda.is_available = _orig

    result = defaultdict(list)
    current_tokens = []
    current_type = None

    for segment in segments:
        for token in segment:
            main_tag = next(
                (t["tag"] for t in token.pred_tag if t["tag"] not in ("O", "<pad>")),
                "O",
            )
            if main_tag.startswith("B-"):
                if current_tokens and current_type:
                    result[current_type].append(" ".join(current_tokens))
                current_tokens = [token.text]
                current_type = main_tag[2:]
            elif main_tag.startswith("I-") and current_type:
                current_tokens.append(token.text)
            else:
                if current_tokens and current_type:
                    result[current_type].append(" ".join(current_tokens))
                current_tokens = []
                current_type = None

    if current_tokens and current_type:
        result[current_type].append(" ".join(current_tokens))

    return dict(result)


def _ner_analyze(witnesses: dict) -> dict:
    """يحلّل الشهادات بالـ NER ويرجع نفس response الـ analyze القديمة."""
    from collections import defaultdict
    print("[NER] starting analysis...")

    witness_entities = {wid: _run_ner(text) for wid, text in witnesses.items()}

    contradictions, possible, agreements = [], [], []
    contradiction_count = defaultdict(int)
    witness_ids = list(witnesses.keys())

    for i in range(len(witness_ids)):
        for j in range(i + 1, len(witness_ids)):
            wa, wb = witness_ids[i], witness_ids[j]
            ents_a, ents_b = witness_entities[wa], witness_entities[wb]
            all_types = set(ents_a) | set(ents_b)

            for etype in all_types:
                vals_a = ents_a.get(etype, [])
                vals_b = ents_b.get(etype, [])

                if not vals_a or not vals_b:
                    possible.append({
                        "witness_a": wa, "witness_b": wb, "axis": etype,
                        "claim_a": {"text": " ".join(vals_a), "axis": etype},
                        "claim_b": {"text": " ".join(vals_b), "axis": etype},
                        "final": {"label": "possible"},
                        "rule": {"name": "ner_missing"},
                    })
                elif set(vals_a) != set(vals_b):
                    contradictions.append({
                        "witness_a": wa, "witness_b": wb, "axis": etype,
                        "claim_a": {"text": " ".join(vals_a), "axis": etype},
                        "claim_b": {"text": " ".join(vals_b), "axis": etype},
                        "final": {"label": "contradiction"},
                        "rule": {"name": "ner_mismatch"},
                    })
                    contradiction_count[wa] += 1
                    contradiction_count[wb] += 1
                else:
                    agreements.append({
                        "witness_a": wa, "witness_b": wb, "axis": etype,
                        "claim_a": {"text": " ".join(vals_a), "axis": etype},
                        "claim_b": {"text": " ".join(vals_b), "axis": etype},
                    })

    outlier_id = None
    is_significant = False
    if contradiction_count:
        outlier_id = max(contradiction_count, key=contradiction_count.get)
        counts = sorted(contradiction_count.values(), reverse=True)
        is_significant = len(counts) >= 2 and counts[0] - counts[1] >= 2 or (len(counts) == 1 and counts[0] > 0)

    total_claims = sum(len(v) for ents in witness_entities.values() for v in ents.values())
    n = len(witness_ids)

    return {
        "summary": {
            "total_witnesses": n,
            "total_claims": total_claims,
            "total_pairs": n * (n - 1) // 2,
            "contradictions": len(contradictions),
            "possible": len(possible),
            "agreements": len(agreements),
        },
        "outlier": {
            "witness_id": outlier_id,
            "is_significant": is_significant,
            "consistency_score": None,
            "gap_from_next": None,
        },
        "contradictions": contradictions,
        "possible": possible,
        "agreements": agreements,
    }


def _has_content(item: dict) -> bool:
    """يتحقق إن الـ item فيه نص حقيقي في claim_a و claim_b."""
    text_a = item.get("claim_a", {}).get("text", "").strip()
    text_b = item.get("claim_b", {}).get("text", "").strip()
    return bool(text_a) and bool(text_b)


def _merge_reports(llm_report: dict | None, ner_report: dict | None) -> dict:
    """يدمج نتائج LLM و NER ويزيل المكررات."""
    base = llm_report if llm_report else ner_report
    if not llm_report or not ner_report:
        if base:
            base["possible"] = [p for p in base.get("possible", []) if _has_content(p)]
            base["summary"]["possible"] = len(base["possible"])
        return base

    def dedup(items: list, key_fn) -> list:
        seen = set()
        result = []
        for item in items:
            k = key_fn(item)
            if k not in seen:
                seen.add(k)
                result.append(item)
        return result

    def item_key(item):
        return (
            frozenset([item.get("witness_a", ""), item.get("witness_b", "")]),
            item.get("axis", "").lower(),
        )

    merged_contradictions = dedup(
        llm_report.get("contradictions", []) + ner_report.get("contradictions", []),
        item_key,
    )
    merged_possible = dedup(
        [p for p in llm_report.get("possible", []) + ner_report.get("possible", []) if _has_content(p)],
        item_key,
    )
    merged_agreements = dedup(
        llm_report.get("agreements", []) + ner_report.get("agreements", []),
        item_key,
    )

    n = llm_report["summary"]["total_witnesses"]
    return {
        "summary": {
            "total_witnesses": n,
            "total_claims": llm_report["summary"]["total_claims"],
            "total_pairs": n * (n - 1) // 2,
            "contradictions": len(merged_contradictions),
            "possible": len(merged_possible),
            "agreements": len(merged_agreements),
        },
        "outlier": llm_report.get("outlier", ner_report.get("outlier", {})),
        "contradictions": merged_contradictions,
        "possible": merged_possible,
        "agreements": merged_agreements,
    }


@app.post(
    "/analyze",
    response_model=AnalyzeResponse,
    tags=["Analysis"],
    summary="تحليل شهادات الشهود",
    description="يشغّل LLM و NER معاً ويدمج النتائج للحصول على أشمل تحليل",
)
def analyze(req: AnalyzeRequest, request: Request):
    print(f"[ANALYZE] request from {request.client.host}")
    if len(req.witnesses) < 2:
        raise HTTPException(status_code=400, detail="يجب إدخال شاهدين على الأقل")
    try:
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            llm_future = executor.submit(llm_analyze, req.witnesses)
            ner_future = executor.submit(_ner_analyze, req.witnesses)
            llm_report = llm_future.result()
            ner_report = ner_future.result()

        if llm_report is None and ner_report is None:
            report = analyze_case(req.witnesses, debug=False)
            return report

        return _merge_reports(llm_report, ner_report)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/summarize",
    response_model=SummarizeResponse,
    tags=["Summarization"],
    summary="تلخيص شهادات الشهود",
    description="""
يستقبل شهادات شاهدين أو أكثر ويعيد تقريراً تحليلياً يشمل:
- **summary**: تقرير نصي شامل بالعربية
- **contradictions_count**: عدد التناقضات المكتشفة
- **agreements_count**: عدد نقاط الاتفاق
- **outlier_witness**: الشاهد الأكثر اختلافاً
""",
)
def summarize(req: SummarizeRequest, request: Request):
    print(f"[SUMMARIZE] request from {request.client.host}")
    if len(req.witnesses) < 2:
        raise HTTPException(
            status_code=400,
            detail="يجب إدخال شاهدين على الأقل",
        )

    try:
        report = llm_analyze(req.witnesses)
        if report is None:
            print("[API] LLM unavailable — falling back to symbolic engine")
            report = analyze_case(req.witnesses, debug=False)

        extra = {
            "victims": [v.model_dump() for v in req.victims] if req.victims else [],
            "forensic_summary": req.forensic_summary or "",
            "evidence": [e.model_dump() for e in req.evidence] if req.evidence else [],
            "suspects": [s.model_dump() for s in req.suspects] if req.suspects else [],
        }

        summary_text = generate_case_summary(report, extra)

        return {
            "summary": summary_text,
            "contradictions_count": report["summary"].get("contradictions", 0),
            "agreements_count": report["summary"].get("agreements", 0),
            "outlier_witness": report.get("outlier", {}).get("witness_id", ""),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────
# موديلات الترجمة
# ─────────────────────────────────────────────
class TranslateRequest(BaseModel):
    texts: List[str] = Field(
        ...,
        description="قائمة النصوص باللهجة السورية (نص واحد أو أكثر)",
        example=["شو عم تعمل؟", "وين رحت امبارح؟"],
    )


class TranslateResult(BaseModel):
    input_text: str
    msa_text: str


class TranslateResponse(BaseModel):
    results: List[TranslateResult]


# ─────────────────────────────────────────────
# Endpoints — Translation
# ─────────────────────────────────────────────
@app.get("/translate/health", tags=["System"])
def translate_health():
    """التحقق من حالة نموذج الترجمة."""
    loaded = _translation_model is not None
    device = _translation_device or ("cuda" if torch.cuda.is_available() else "cpu")
    return {
        "status": "ok",
        "model": _SHAMI_MODEL_NAME,
        "loaded": loaded,
        "device": device,
    }


@app.post(
    "/translate",
    response_model=TranslateResponse,
    tags=["Translation"],
    summary="ترجمة نصوص من اللهجة السورية إلى العربية الفصحى",
    description="يستقبل قائمة نصوص (نص واحد أو أكثر) باللهجة السورية ويعيدها مترجمة إلى الفصحى.",
)
def translate(req: TranslateRequest):
    if not req.texts:
        raise HTTPException(status_code=400, detail="القائمة فارغة")
    try:
        _load_translation_model()
        results = [
            {"input_text": t, "msa_text": _syrian_to_msa(t.strip())}
            for t in req.texts
        ]
        return {"results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ═════════════════════════════════════════════════════════════════════════════
# Whisper ASR — تفريغ الصوت العربي
# ═════════════════════════════════════════════════════════════════════════════

_WHISPER_MODEL_DIR   = Path(r"C:\Users\Owner\Desktop\dataset_clean\whisper-ar-production")
_WHISPER_DATASET_DIR = Path(r"C:\Users\Owner\Desktop\dataset_clean")
_WHISPER_MANIFEST    = _WHISPER_DATASET_DIR / "segmented_manifest.csv"
_WHISPER_CLEAN_CSV   = _WHISPER_DATASET_DIR / "segmented_manifest_clean.csv"
_FFMPEG_EXE          = imageio_ffmpeg.get_ffmpeg_exe()
_AUDIO_EXTENSIONS    = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}

_whisper_processor: Optional[WhisperProcessor] = None
_whisper_model:     Optional[PeftModel]        = None
_whisper_device:    str = "cuda" if torch.cuda.is_available() else "cpu"

_asr_jobs: Dict[str, dict] = {}
_asr_jobs_lock = threading.Lock()


def _asr_set_job(job_id: str, status: str, detail: str = ""):
    with _asr_jobs_lock:
        _asr_jobs[job_id] = {"status": status, "detail": detail}


def _load_whisper():
    global _whisper_processor, _whisper_model
    if _whisper_model is None:
        _whisper_processor = WhisperProcessor.from_pretrained(
            _WHISPER_MODEL_DIR, language="ar", task="transcribe"
        )
        dtype = torch.float16 if _whisper_device == "cuda" else torch.float32
        base = WhisperForConditionalGeneration.from_pretrained(
            "openai/whisper-large-v3",
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        _whisper_model = PeftModel.from_pretrained(base, _WHISPER_MODEL_DIR).eval().to(_whisper_device)
    return _whisper_processor, _whisper_model


def _load_audio(path: str, sr: int = 16000) -> np.ndarray:
    cmd = [_FFMPEG_EXE, "-i", path, "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", str(sr), "-"]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if result.returncode != 0:
        raise ValueError("فشل تحميل الملف الصوتي")
    return np.frombuffer(result.stdout, np.int16).astype(np.float32) / 32768.0


# ── /asr/health ───────────────────────────────────────────────────────────────

@app.get("/asr/health", tags=["ASR"])
def asr_health():
    """حالة نموذج التفريغ الصوتي."""
    return {"status": "ok", "device": _whisper_device, "model_loaded": _whisper_model is not None}


# ── /asr/transcribe ───────────────────────────────────────────────────────────

@app.post("/asr/transcribe", tags=["ASR"], summary="تفريغ ملف صوتي إلى نص عربي")
async def asr_transcribe(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in _AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"امتداد غير مدعوم: {suffix}. المدعومة: {', '.join(_AUDIO_EXTENSIONS)}",
        )

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        processor, model = _load_whisper()
        audio  = _load_audio(tmp_path)
        inputs = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").to(_whisper_device)
        inputs.input_features = inputs.input_features.to(model.dtype)
        forced_ids = processor.get_decoder_prompt_ids(language="ar", task="transcribe")
        with torch.no_grad():
            predicted_ids = model.generate(inputs.input_features, forced_decoder_ids=forced_ids)
        text = processor.tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"خطأ أثناء التفريغ: {e}")
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return {"filename": file.filename, "transcription": text}


# ── /asr/filter-manifest ──────────────────────────────────────────────────────

class FilterManifestRequest(BaseModel):
    input_csv:        Optional[str] = None
    output_csv:       Optional[str] = None
    min_duration_sec: float = 3.0
    max_wer:          float = 0.45
    min_words:        int   = 3


@app.post("/asr/filter-manifest", tags=["ASR"], summary="فلترة segmented_manifest.csv")
def asr_filter_manifest(req: FilterManifestRequest):
    input_path  = Path(req.input_csv)  if req.input_csv  else _WHISPER_MANIFEST
    output_path = Path(req.output_csv) if req.output_csv else _WHISPER_CLEAN_CSV

    if not input_path.exists():
        raise HTTPException(status_code=404, detail=f"الملف غير موجود: {input_path}")

    df    = pd.read_csv(input_path, encoding="utf-8-sig")
    total = len(df)

    mask_dur   = df["duration_sec"] >= req.min_duration_sec
    mask_wer   = df["reference_teacher_wer"] <= req.max_wer
    mask_words = df["text"].apply(lambda t: len(str(t).split())) >= req.min_words
    mask_all   = mask_dur & mask_wer & mask_words
    df_clean   = df[mask_all].reset_index(drop=True)
    kept       = len(df_clean)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(output_path, index=False, encoding="utf-8-sig")

    return {
        "total":            total,
        "kept":             kept,
        "dropped":          total - kept,
        "dropped_duration": int((~mask_dur).sum()),
        "dropped_wer":      int((~mask_wer).sum()),
        "dropped_words":    int((~mask_words).sum()),
        "output_csv":       str(output_path),
    }


# ── /asr/segment ──────────────────────────────────────────────────────────────

class SegmentRequest(BaseModel):
    dataset_dir:          Optional[str] = None
    teacher_model:        str   = "openai/whisper-large-v3"
    output_csv:           Optional[str] = None
    teacher_chunk_length: float = 28.0
    teacher_batch_size:   int   = 8
    min_segment_seconds:  float = 2.0
    max_segment_seconds:  float = 28.0
    min_segment_words:    int   = 3
    max_reference_wer:    float = 0.55


def _run_segment_job(job_id: str, req: SegmentRequest):
    _asr_set_job(job_id, "running")
    script = Path(r"C:\Users\Owner\Desktop\dataset_clean\code\whisper_long_audio_production.py")
    cmd = [
        sys.executable, str(script), "segment",
        "--dataset-dir",          str(req.dataset_dir or _WHISPER_DATASET_DIR),
        "--teacher-model",        req.teacher_model,
        "--output-csv",           str(req.output_csv or _WHISPER_MANIFEST),
        "--teacher-chunk-length", str(req.teacher_chunk_length),
        "--teacher-batch-size",   str(req.teacher_batch_size),
        "--min-segment-seconds",  str(req.min_segment_seconds),
        "--max-segment-seconds",  str(req.max_segment_seconds),
        "--min-segment-words",    str(req.min_segment_words),
        "--max-reference-wer",    str(req.max_reference_wer),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    status = "done" if result.returncode == 0 else "failed"
    _asr_set_job(job_id, status, (result.stdout if result.returncode == 0 else result.stderr)[-500:])


@app.post("/asr/segment", tags=["ASR"], summary="تقطيع الصوتيات الطويلة (background)")
def asr_segment(req: SegmentRequest, background_tasks: BackgroundTasks):
    job_id = f"segment_{len(_asr_jobs)}"
    _asr_set_job(job_id, "queued")
    background_tasks.add_task(_run_segment_job, job_id, req)
    return {"job_id": job_id, "message": "بدأ التقطيع — تابع عبر /asr/jobs/{job_id}"}


# ── /asr/train ────────────────────────────────────────────────────────────────

class TrainRequest(BaseModel):
    manifest_csv:     Optional[str] = None
    output_dir:       Optional[str] = None
    model_name:       str   = "openai/whisper-large-v3"
    learning_rate:    float = 5e-5
    train_batch_size: int   = 1
    eval_batch_size:  int   = 1
    grad_accum_steps: int   = 16
    num_train_epochs: int   = 3
    use_lora:         bool  = False
    use_8bit:         bool  = False


def _run_train_job(job_id: str, req: TrainRequest):
    _asr_set_job(job_id, "running")
    script = Path(r"C:\Users\Owner\Desktop\dataset_clean\code\whisper_long_audio_production.py")
    cmd = [
        sys.executable, str(script), "train",
        "--manifest-csv",     str(req.manifest_csv or _WHISPER_MANIFEST),
        "--output-dir",       str(req.output_dir or _WHISPER_MODEL_DIR),
        "--model-name",       req.model_name,
        "--learning-rate",    str(req.learning_rate),
        "--train-batch-size", str(req.train_batch_size),
        "--eval-batch-size",  str(req.eval_batch_size),
        "--grad-accum-steps", str(req.grad_accum_steps),
        "--num-train-epochs", str(req.num_train_epochs),
    ]
    if req.use_lora:  cmd.append("--use-lora")
    if req.use_8bit:  cmd.append("--use-8bit")
    result = subprocess.run(cmd, capture_output=True, text=True)
    status = "done" if result.returncode == 0 else "failed"
    _asr_set_job(job_id, status, (result.stdout if result.returncode == 0 else result.stderr)[-500:])


@app.post("/asr/train", tags=["ASR"], summary="تدريب نموذج Whisper (background)")
def asr_train(req: TrainRequest, background_tasks: BackgroundTasks):
    job_id = f"train_{len(_asr_jobs)}"
    _asr_set_job(job_id, "queued")
    background_tasks.add_task(_run_train_job, job_id, req)
    return {"job_id": job_id, "message": "بدأ التدريب — تابع عبر /asr/jobs/{job_id}"}


# ── /asr/jobs/{job_id} ────────────────────────────────────────────────────────

@app.get("/asr/jobs/{job_id}", tags=["ASR"], summary="حالة job الـ segment أو train")
def asr_job_status(job_id: str):
    with _asr_jobs_lock:
        job = _asr_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job غير موجود")
    return {"job_id": job_id, **job}
