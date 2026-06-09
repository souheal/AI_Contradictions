"""
الإعدادات المركزية للمشروع
"""

import os

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR   = os.path.join(BASE_DIR, "datasets")
SRC_DIR    = os.path.join(BASE_DIR, "src")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================
# نموذج LLM — Ollama
# =============================================
OLLAMA_MODEL = "qwen2.5:7b"

# =============================================
# Thresholds
# =============================================
MIN_SIGNAL_THRESHOLD          = 0.20
FINAL_AGREEMENT_THRESHOLD     = 0.80
FINAL_POSSIBLE_THRESHOLD      = 0.38
FINAL_CONTRADICTION_THRESHOLD = 0.45

# =============================================
# موثوقية الشهود
# =============================================
RELIABILITY_LABELS = {
    (0.80, 1.00): "موثوق",
    (0.60, 0.80): "متوسط الموثوقية",
    (0.40, 0.60): "مشكوك فيه",
    (0.00, 0.40): "غير موثوق",
}

def get_reliability_label(score: float) -> str:
    for (low, high), label in RELIABILITY_LABELS.items():
        if low <= score <= high:
            return label
    return "غير محدد"

# =============================================
# خطورة التناقض
# =============================================
SEVERITY_LEVELS = {
    (0.85, 1.00): "عالي",
    (0.60, 0.85): "متوسط",
    (0.00, 0.60): "منخفض",
}

def get_severity(score: float) -> str:
    for (low, high), label in SEVERITY_LEVELS.items():
        if low <= score <= high:
            return label
    return "منخفض"
