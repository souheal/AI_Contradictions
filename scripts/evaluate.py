"""
يقيّم دقة النظام على test_dataset.json
يحسب: precision, recall, f1, accuracy
"""

import sys
import os
import json

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.contradiction_engine import analyze_case

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "datasets", "test_dataset.json")

# =============================================
# تحميل الـ dataset
# =============================================
with open(DATA_PATH, encoding="utf-8") as f:
    dataset = json.load(f)

cases = dataset["cases"]
print(f"عدد الحالات: {len(cases)}")
print("=" * 55)

# =============================================
# تشغيل النظام على كل حالة
# =============================================
results = []
tp = fp = tn = fn = 0
errors = []

for i, case in enumerate(cases, 1):
    print(f"[{i:03d}/{len(cases)}] {case['case_id']}...", end="\r")

    try:
        report   = analyze_case(case["witnesses"])
        n_contra = report["summary"]["contradictions"]
        n_poss   = report["summary"]["possible"]

        # النظام يحكم تناقض إذا في تناقض مؤكد أو محتمل
        predicted = "contradiction" if (n_contra + n_poss) > 0 else "no_contradiction"
        expected  = "contradiction" if case["expected"] == "contradiction" else "no_contradiction"

        correct = predicted == expected

        if expected == "contradiction" and predicted == "contradiction":
            tp += 1
        elif expected == "contradiction" and predicted == "no_contradiction":
            fn += 1
        elif expected != "contradiction" and predicted == "contradiction":
            fp += 1
        else:
            tn += 1

        results.append({
            "case_id":   case["case_id"],
            "expected":  expected,
            "predicted": predicted,
            "correct":   correct,
            "n_contra":  n_contra,
            "n_poss":    n_poss,
        })

        if not correct:
            errors.append({
                "case_id":  case["case_id"],
                "expected": expected,
                "predicted": predicted,
                "شاهد_1":  list(case["witnesses"].values())[0],
                "شاهد_2":  list(case["witnesses"].values())[1],
            })

    except Exception as e:
        print(f"\n  [خطأ في {case['case_id']}]: {e}")

# =============================================
# الإحصاءات
# =============================================
total    = tp + fp + tn + fn
accuracy = (tp + tn) / total if total else 0
precision = tp / (tp + fp) if (tp + fp) else 0
recall    = tp / (tp + fn) if (tp + fn) else 0
f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

print("\n" + "=" * 55)
print("النتائج")
print("=" * 55)
print(f"  الحالات الكلية:  {total}")
print(f"  صح:              {tp + tn}")
print(f"  غلط:             {fp + fn}")
print()
print(f"  Accuracy:   {accuracy:.1%}")
print(f"  Precision:  {precision:.1%}")
print(f"  Recall:     {recall:.1%}")
print(f"  F1 Score:   {f1:.1%}")
print()
print(f"  TP={tp}  FP={fp}  TN={tn}  FN={fn}")

# =============================================
# الأخطاء
# =============================================
if errors:
    print(f"\n── الأخطاء ({len(errors)}) ──")
    for e in errors[:10]:
        print(f"\n  [{e['case_id']}] expected={e['expected']} predicted={e['predicted']}")
        print(f"    شاهد_1: {e['شاهد_1'][:70]}")
        print(f"    شاهد_2: {e['شاهد_2'][:70]}")

# حفظ النتائج
out = os.path.join(BASE_DIR, "output", "evaluation_results.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump({
        "metrics": {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        },
        "results": results,
        "errors":  errors,
    }, f, ensure_ascii=False, indent=2)

print(f"\nمحفوظ في: {out}")
