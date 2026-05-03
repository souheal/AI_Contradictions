"""Optional NLI fallback with lazy loading and clear unavailability messages."""

from __future__ import annotations

import os
from typing import Any

from config import BASE_DIR


DEFAULT_NLI_PATHS = (
    os.path.join(BASE_DIR, "models", "nli", "final_xlm"),
    os.path.join(BASE_DIR, "models", "nli", "final"),
    os.path.join(BASE_DIR, "models", "cache", "xlm_nli"),
)


class NLIDetector:
    def __init__(self) -> None:
        self._loaded = False
        self._available = False
        self._error: str | None = None
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._device = "cpu"

    @property
    def status(self) -> dict[str, Any]:
        return {
            "loaded": self._loaded,
            "available": self._available,
            "error": self._error,
            "device": self._device,
        }

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            import torch
            import torch.nn.functional as functional
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except Exception as exc:  # pragma: no cover - depends on environment
            self._error = f"NLI dependencies unavailable: {exc}"
            self._available = False
            return

        model_path = next((path for path in DEFAULT_NLI_PATHS if os.path.exists(path)), None)
        if not model_path:
            self._error = "No local NLI model directory was found under models/."
            self._available = False
            return

        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
            model.eval()
        except Exception as exc:  # pragma: no cover - depends on local model files
            self._error = f"Failed to load NLI model from {model_path}: {exc}"
            self._available = False
            return

        self._torch = torch
        self._functional = functional
        self._tokenizer = tokenizer
        self._model = model
        self._device = device
        self._available = True

    def predict(self, premise: str, hypothesis: str) -> dict[str, Any]:
        self._load()
        if not self._available:
            return {
                "available": False,
                "verdict": "unavailable",
                "score": 0.0,
                "reason": self._error or "NLI model unavailable.",
            }

        encoded = self._tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(self._device)
        with self._torch.no_grad():
            logits = self._model(**encoded).logits
            probs = self._functional.softmax(logits, dim=-1)[0].tolist()
        labels = self._model.config.id2label
        predicted_index = int(self._torch.argmax(logits, dim=-1)[0])
        raw_label = labels[predicted_index].lower()
        if "contra" in raw_label:
            verdict = "contradiction"
        elif "entail" in raw_label:
            verdict = "agreement"
        else:
            verdict = "neutral"
        contradiction_score = max(probs) if verdict == "contradiction" else probs[predicted_index]
        return {
            "available": True,
            "verdict": verdict,
            "score": round(float(contradiction_score), 4),
            "label": raw_label,
        }


_DETECTOR = NLIDetector()


def predict_nli(premise: str, hypothesis: str) -> dict[str, Any]:
    return _DETECTOR.predict(premise, hypothesis)


def get_nli_status() -> dict[str, Any]:
    return _DETECTOR.status
