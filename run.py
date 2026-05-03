"""
ConsistencyAi — نقطة الدخول الرئيسية
شغّل النظام كاملاً بأمر واحد:
    python run.py
"""

import sys
import os
import json

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# =============================================
# تحميل المكونات
# =============================================
print("=" * 60)
print("      ConsistencyAi — نظام كشف التناقضات")
print("=" * 60)
print("\nجاري تحميل النماذج...\n")

from src.contradiction_engine import analyze_case
from src.report_generator     import generate_report

# =============================================
# شهادات الاختبار الافتراضية
# =============================================
DEFAULT_WITNESSES = {
    "w1": """رأيت رجلاً طويلاً يرتدي معطفاً أسود دخل المحل الساعة التاسعة مساءً.
             كان وحيداً ويمشي بسرعة. أخذ المحفظة من فوق الطاولة وفرّ من الباب الخلفي.""",

    "w2": """الشخص كان قصيراً ويلبس جاكيت رمادي، وصل قبل العاشرة بشوي.
             شفت معه شخص ثاني واقف برا. خرجوا من نفس الباب الخلفي مع بعض.""",

    "w3": """لاحظت رجل بمعطف داكن دخل نحو التاسعة والنصف.
             ما كان معه حدا. أخذ شي من الطاولة وراح."""
}

# =============================================
# إدخال الشهادات
# =============================================
def get_witnesses_from_user() -> dict:
    """يطلب من المستخدم إدخال الشهادات يدوياً"""
    witnesses = {}
    print("\nأدخل شهادات الشهود (اتركها فارغة للانتهاء):")
    print("-" * 40)

    i = 1
    while True:
        wid = f"w{i}"
        print(f"\n[شاهد {i}] اكتب الشهادة (أو اضغط Enter للانتهاء):")
        lines = []
        while True:
            line = input("  > ")
            if line == "":
                break
            lines.append(line)

        if not lines:
            break

        witnesses[wid] = " ".join(lines)
        i += 1

    return witnesses


def get_witnesses_from_file(path: str) -> dict:
    """يقرأ الشهادات من ملف JSON"""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    # دعم صيغتين: {w1: "نص"} أو {w1: {text: "نص"}}
    witnesses = {}
    for wid, val in data.items():
        if isinstance(val, str):
            witnesses[wid] = val
        elif isinstance(val, dict) and "text" in val:
            witnesses[wid] = val["text"]
        elif isinstance(val, dict) and "original_text" in val:
            witnesses[wid] = val["original_text"]

    return witnesses


# =============================================
# الواجهة الرئيسية
# =============================================
def main():
    print("\nاختر طريقة الإدخال:")
    print("  [1] استخدام شهادات الاختبار الافتراضية")
    print("  [2] إدخال شهادات يدوياً")
    print("  [3] تحميل من ملف JSON")

    choice = input("\nاختيارك (1/2/3): ").strip()

    if choice == "1":
        witnesses = DEFAULT_WITNESSES
        case_id   = "CASE-TEST"
        print("\n✅ تم تحميل الشهادات الافتراضية.")

    elif choice == "2":
        witnesses = get_witnesses_from_user()
        if not witnesses:
            print("❌ لا توجد شهادات. إنهاء البرنامج.")
            return
        case_id = input("\nرقم القضية (مثال: CASE-001): ").strip() or "CASE-001"

    elif choice == "3":
        path = input("\nمسار ملف JSON: ").strip().strip('"')
        if not os.path.exists(path):
            print(f"❌ الملف غير موجود: {path}")
            return
        witnesses = get_witnesses_from_file(path)
        if not witnesses:
            print("❌ الملف فارغ أو صيغته غير مدعومة.")
            return
        case_id = input("رقم القضية (مثال: CASE-001): ").strip() or "CASE-001"
        print(f"\n✅ تم تحميل {len(witnesses)} شهادة من الملف.")

    else:
        print("❌ اختيار غير صحيح.")
        return

    # عرض الشهادات المحملة
    print(f"\n{'─' * 40}")
    print(f"عدد الشهود: {len(witnesses)}")
    for wid, text in witnesses.items():
        preview = text.strip()[:60].replace("\n", " ")
        print(f"  {wid}: {preview}...")
    print(f"{'─' * 40}")

    # =============================================
    # تشغيل التحليل
    # =============================================
    confirm = input("\nابدأ التحليل؟ (y/n): ").strip().lower()
    if confirm not in ("y", "yes", "نعم", "اي", ""):
        print("تم الإلغاء.")
        return

    debug_choice = input("تفعيل debug mode وحفظ مراحل الـ pipeline؟ (y/n): ").strip().lower()
    debug_enabled = debug_choice in ("y", "yes", "نعم", "اي")

    print()
    report = analyze_case(witnesses, debug=debug_enabled)

    # =============================================
    # توليد التقرير
    # =============================================
    print()
    generate_report(report, case_id=case_id, print_report=True, save=True)
    if report.get("debug_path"):
        print(f"Debug JSON : {report['debug_path']}")


# =============================================
# التشغيل
# =============================================
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nتم الإيقاف.")
