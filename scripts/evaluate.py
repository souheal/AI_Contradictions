"""
evaluate.py - تقييم شامل لنظام كشف التناقضات مقارنةً بـ ground truth
الاستخدام:
    py scripts/evaluate.py           # يقيّم أول 10 حالات
    py scripts/evaluate.py 20        # يقيّم أول 20 حالة
    py scripts/evaluate.py all       # يقيّم جميع الـ 100 حالة
"""

import json
import sys
import os
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llm_analyzer import llm_analyze

# ─── تطبيع أسماء المحاور ────────────────────────────────────
AXIS_MAP = {
    "time":     "action",
    "identity": "object",
    "general":  "action",
}

def normalize_axis(ax: str) -> str:
    return AXIS_MAP.get(ax.strip().lower(), ax.strip().lower())

# ─── مطابقة زوج الشهود ───────────────────────────────────────
def same_pair(wa1, wb1, wa2, wb2) -> bool:
    return frozenset([wa1, wb1]) == frozenset([wa2, wb2])

# ─── تقييم حالة واحدة ────────────────────────────────────────
def evaluate_case(detected: dict, ground_truth: dict) -> dict:
    gt_c  = ground_truth.get("contradictions", [])
    gt_ag = ground_truth.get("agreements", [])
    gt_outlier = ground_truth.get("outlier", "")

    det_c  = detected.get("contradictions", [])
    det_ag = detected.get("agreements", [])

    outlier_info = detected.get("outlier", {})
    det_outlier = outlier_info.get("witness_id", "") if isinstance(outlier_info, dict) else str(outlier_info)

    # ── مطابقة التناقضات ──────────────────────────
    matched_gt = set()
    tp_pair = 0
    tp_axis = 0

    for dc in det_c:
        dwa = dc.get("witness_a", "")
        dwb = dc.get("witness_b", "")
        dax = normalize_axis(dc.get("axis", ""))
        for j, gc in enumerate(gt_c):
            if j in matched_gt:
                continue
            if same_pair(dwa, dwb, gc["witness_a"], gc["witness_b"]):
                tp_pair += 1
                matched_gt.add(j)
                if dax == normalize_axis(gc.get("axis", "")):
                    tp_axis += 1
                break

    # ── مطابقة الاتفاقات ──────────────────────────
    matched_gt_ag = set()
    tp_ag = 0
    for da in det_ag:
        dwa = da.get("witness_a", "")
        dwb = da.get("witness_b", "")
        for j, ga in enumerate(gt_ag):
            if j in matched_gt_ag:
                continue
            if same_pair(dwa, dwb, ga["witness_a"], ga["witness_b"]):
                tp_ag += 1
                matched_gt_ag.add(j)
                break

    return {
        "gt_contradictions":  len(gt_c),
        "det_contradictions": len(det_c),
        "tp_pair":  tp_pair,
        "tp_axis":  tp_axis,
        "gt_agreements":  len(gt_ag),
        "det_agreements": len(det_ag),
        "tp_agreements":  tp_ag,
        "gt_outlier":  gt_outlier,
        "det_outlier": det_outlier,
        "outlier_correct": int(det_outlier == gt_outlier),
    }

# ─── تصنيف نتيجة الحالة ─────────────────────────────────────
def case_status(m: dict) -> str:
    gt  = m["gt_contradictions"]
    det = m["det_contradictions"]
    tp  = m["tp_pair"]
    if tp == gt and det == gt:
        return "perfect"
    if tp == gt:
        return "found_all"
    if tp > 0:
        return "partial"
    return "missed"

# ─── Precision / Recall / F1 ────────────────────────────────
def prf(tp, pred, actual):
    p = tp / pred   if pred   > 0 else 0.0
    r = tp / actual if actual > 0 else 0.0
    f = 2*p*r / (p+r) if (p+r) > 0 else 0.0
    return p, r, f

# ─── الدالة الرئيسية ─────────────────────────────────────────
def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "10"
    dataset_path = ROOT / "datasets" / "contradiction_dataset.json"

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    cases = data["dataset"]["cases"]

    n = len(cases) if arg.lower() == "all" else min(int(arg), len(cases))
    cases_to_eval = cases[:n]

    print("=" * 65)
    print(f"  تقييم نظام كشف التناقضات — {n} حالة")
    print("=" * 65)

    all_metrics = []
    case_rows   = []
    failed_ids  = []

    for i, case in enumerate(cases_to_eval):
        cid   = case["case_id"]
        ctype = case["crime_type"]
        print(f"\n[{i+1:02d}/{n}] Case {cid} ({ctype})")

        try:
            result = llm_analyze(case["witnesses"])
            if result is None:
                raise RuntimeError("llm_analyze returned None")

            m = evaluate_case(result, case["ground_truth"])
            all_metrics.append(m)

            status = case_status(m)
            out_tag = "OK" if m["outlier_correct"] else f"WRONG (got={m['det_outlier']} want={m['gt_outlier']})"
            print(f"    Contradictions  GT:{m['gt_contradictions']} Det:{m['det_contradictions']} TP:{m['tp_pair']} Axis:{m['tp_axis']}  [{status}]")
            print(f"    Agreements      GT:{m['gt_agreements']} Det:{m['det_agreements']} TP:{m['tp_agreements']}")
            print(f"    Outlier         {out_tag}")

            p, r, f = prf(m["tp_pair"], m["det_contradictions"], m["gt_contradictions"])
            case_rows.append({
                "case_id": cid, "crime_type": ctype, "status": status,
                "gt_c": m["gt_contradictions"], "det_c": m["det_contradictions"],
                "tp_pair": m["tp_pair"], "tp_axis": m["tp_axis"],
                "gt_ag": m["gt_agreements"], "det_ag": m["det_agreements"], "tp_ag": m["tp_agreements"],
                "outlier_correct": m["outlier_correct"],
                "precision_c": round(p, 3), "recall_c": round(r, 3), "f1_c": round(f, 3),
            })

        except Exception as e:
            print(f"    ERROR: {e}")
            failed_ids.append(cid)

    if not all_metrics:
        print("\nNo results.")
        return

    # ─── تجميع النتائج ────────────────────────────────────────
    total_gt_c   = sum(m["gt_contradictions"]  for m in all_metrics)
    total_det_c  = sum(m["det_contradictions"] for m in all_metrics)
    total_tp_c   = sum(m["tp_pair"]            for m in all_metrics)
    total_tp_ax  = sum(m["tp_axis"]            for m in all_metrics)
    total_gt_ag  = sum(m["gt_agreements"]      for m in all_metrics)
    total_det_ag = sum(m["det_agreements"]      for m in all_metrics)
    total_tp_ag  = sum(m["tp_agreements"]       for m in all_metrics)
    total_out_ok = sum(m["outlier_correct"]     for m in all_metrics)

    p_c,  r_c,  f_c  = prf(total_tp_c,  total_det_c,  total_gt_c)
    p_ag, r_ag, f_ag = prf(total_tp_ag, total_det_ag, total_gt_ag)
    ax_acc  = total_tp_ax / total_tp_c if total_tp_c > 0 else 0.0
    out_acc = total_out_ok / len(all_metrics)

    status_counts = {}
    for row in case_rows:
        s = row["status"]
        status_counts[s] = status_counts.get(s, 0) + 1

    print("\n" + "=" * 65)
    print("  EVALUATION SUMMARY")
    print("=" * 65)
    print(f"  Cases evaluated : {len(all_metrics)} / {n}  (failed: {len(failed_ids)})")
    print(f"  Perfect cases   : {status_counts.get('perfect', 0)}")
    print(f"  Found-all cases : {status_counts.get('found_all', 0)}")
    print(f"  Partial cases   : {status_counts.get('partial', 0)}")
    print(f"  Missed cases    : {status_counts.get('missed', 0)}")
    print()
    print("  [ CONTRADICTION DETECTION ]")
    print(f"    Precision      : {p_c:.1%}   ({total_tp_c}/{total_det_c})")
    print(f"    Recall         : {r_c:.1%}   ({total_tp_c}/{total_gt_c})")
    print(f"    F1 Score       : {f_c:.1%}")
    print(f"    Axis Accuracy  : {ax_acc:.1%}   ({total_tp_ax}/{total_tp_c} matched pairs)")
    print()
    print("  [ AGREEMENT DETECTION ]")
    print(f"    Precision      : {p_ag:.1%}   ({total_tp_ag}/{total_det_ag})")
    print(f"    Recall         : {r_ag:.1%}   ({total_tp_ag}/{total_gt_ag})")
    print(f"    F1 Score       : {f_ag:.1%}")
    print()
    print("  [ OUTLIER DETECTION ]")
    print(f"    Accuracy       : {out_acc:.1%}   ({total_out_ok}/{len(all_metrics)})")
    print("=" * 65)

    # ─── حفظ التقرير ──────────────────────────────────────────
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {
        "timestamp": datetime.now().isoformat(),
        "model": "qwen2.5:14b",
        "pipeline": "3-hop LLM",
        "cases_evaluated": len(all_metrics),
        "cases_failed": failed_ids,
        "status_counts": status_counts,
        "contradiction": {
            "precision": round(p_c,  4),
            "recall":    round(r_c,  4),
            "f1":        round(f_c,  4),
            "axis_accuracy": round(ax_acc, 4),
            "tp": total_tp_c,
            "fp": total_det_c - total_tp_c,
            "fn": total_gt_c  - total_tp_c,
        },
        "agreement": {
            "precision": round(p_ag, 4),
            "recall":    round(r_ag, 4),
            "f1":        round(f_ag, 4),
        },
        "outlier": {
            "accuracy": round(out_acc, 4),
            "correct":  total_out_ok,
            "total":    len(all_metrics),
        },
        "per_case": case_rows,
    }

    report_path = ROOT / "datasets" / f"eval_report_{ts}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n  Report saved: {report_path.name}")


if __name__ == "__main__":
    main()
