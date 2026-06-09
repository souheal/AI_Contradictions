import re
import torch
from typing import List
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "Omartificial-Intelligence-Space/SHAMI-MT-2MSA"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
model.eval()

GENERATION_CONFIG = {
    "num_beams": 4,
    "early_stopping": True,
    "repetition_penalty": 3.5,
    "no_repeat_ngram_size": 4,
    "length_penalty": 0.3,
    "renormalize_logits": True,
}

MAX_INPUT_TOKENS = 384
MAX_NEW_TOKENS = 96


def clean_repetition(text: str) -> str:
    text = " ".join(text.split())
    parts = re.split(r'([.!??])', text)
    sentences = []
    current = ""

    for part in parts:
        current += part
        if part in [".", "!", "?", "?"]:
            sentence = current.strip()
            if sentence and sentence not in sentences:
                sentences.append(sentence)
            current = ""

    if current.strip() and current.strip() not in sentences:
        sentences.append(current.strip())

    return " ".join(sentences).strip()


def split_long_text(text: str, max_chars: int = 500):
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


@torch.inference_mode()
def translate_chunk(text: str) -> str:
    prompt = f"\n{text.strip()}"
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_INPUT_TOKENS,
    ).to(device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        **GENERATION_CONFIG,
    )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return clean_repetition(result)


def syrian_to_msa(text: str) -> str:
    chunks = split_long_text(text)
    if not chunks:
        return ""

    translated_chunks = [translate_chunk(chunk) for chunk in chunks]
    final_text = " ".join(chunk for chunk in translated_chunks if chunk)
    return clean_repetition(final_text)


class SingleTextRequest(BaseModel):
    text: str


class BatchTextRequest(BaseModel):
    texts: List[str]


app = FastAPI(title="Syrian to MSA API")


@app.get("/health")
def health():
    return {"status": "ok", "device": device, "model": MODEL_NAME}


@app.post("/translate")
def translate(request: SingleTextRequest):
    return {
        "input_text": request.text,
        "msa_text": syrian_to_msa(request.text),
    }


@app.post("/translate-batch")
def translate_batch(request: BatchTextRequest):
    return {
        "results": [
            {"input_text": text, "msa_text": syrian_to_msa(text)}
            for text in request.texts
        ]
    }
