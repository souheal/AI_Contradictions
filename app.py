"""
ConsistencyAi - واجهة المستخدم
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# =============================================
# الألوان والخطوط
# =============================================
BG = "#0f1117"
BG2 = "#1a1d27"
BG3 = "#242736"
ACCENT = "#4f8ef7"
RED = "#e05c5c"
ORANGE = "#f0a050"
GREEN = "#4caf7d"
YELLOW = "#f0d050"
TEXT = "#e8eaf0"
TEXT_DIM = "#7a7f99"
FONT = ("Segoe UI", 10)
FONT_B = ("Segoe UI", 10, "bold")
FONT_H = ("Segoe UI", 13, "bold")
FONT_T = ("Segoe UI", 18, "bold")

AXIS_LABELS = {
    "appearance": "المظهر",
    "time": "الوقت",
    "location": "الموقع",
    "action": "الفعل",
    "count": "العدد",
    "object": "الأشياء",
    "identity": "الهوية",
    "general": "عام",
    "clothing": "الملابس",
    "movement": "الحركة",
    "payment": "الدفع",
    "intent": "النية",
    "employee_response": "استجابة الموظف",
    "theft_attempt": "محاولة السرقة",
}

SEVERITY_COLORS = {
    "عالي": RED,
    "متوسط": ORANGE,
    "منخفض": YELLOW,
}

# =============================================
# تحميل المحرك في الخلفية
# =============================================
_engine_ready = threading.Event()
_analyze_case = None
_generate_report = None


def _load_models():
    global _analyze_case, _generate_report
    from src.contradiction_engine import analyze_case
    from src.report_generator import generate_report

    _analyze_case = analyze_case
    _generate_report = generate_report
    _engine_ready.set()


# =============================================
# الواجهة الرئيسية
# =============================================
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ConsistencyAi - كشف التناقضات")
        self.geometry("1100x750")
        self.minsize(900, 600)
        self.configure(bg=BG)

        self.witnesses: dict[str, str] = {}
        self.witness_counter = 1

        self._build_ui()
        self._start_loading()

    def _build_ui(self):
        hdr = tk.Frame(self, bg=BG, pady=12)
        hdr.pack(fill="x", padx=20)

        tk.Label(
            hdr,
            text="ConsistencyAi",
            font=FONT_T,
            bg=BG,
            fg=ACCENT,
        ).pack(side="right")
        tk.Label(
            hdr,
            text="نظام كشف التناقضات بين الشهادات",
            font=FONT,
            bg=BG,
            fg=TEXT_DIM,
        ).pack(side="right", padx=10)

        self.status_lbl = tk.Label(
            hdr,
            text="جارٍ تحميل النماذج...",
            font=FONT,
            bg=BG,
            fg=YELLOW,
        )
        self.status_lbl.pack(side="left")

        ttk.Separator(self, orient="horizontal").pack(fill="x")

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=15, pady=10)

        self._build_left(body)
        self._build_right(body)

    def _build_left(self, parent):
        left = tk.Frame(parent, bg=BG2, width=340)
        left.pack(side="right", fill="y", padx=(0, 8))
        left.pack_propagate(False)

        tk.Label(
            left,
            text="إضافة شاهد",
            font=FONT_H,
            bg=BG2,
            fg=TEXT,
        ).pack(pady=(12, 6), padx=12, anchor="e")

        tk.Label(
            left,
            text="اسم / رقم الشاهد:",
            font=FONT,
            bg=BG2,
            fg=TEXT_DIM,
        ).pack(anchor="e", padx=12)

        self.name_var = tk.StringVar(value=f"شاهد {self.witness_counter}")
        name_entry = tk.Entry(
            left,
            textvariable=self.name_var,
            font=FONT,
            bg=BG3,
            fg=TEXT,
            insertbackground=TEXT,
            relief="flat",
            justify="right",
        )
        name_entry.pack(fill="x", padx=12, pady=(2, 8), ipady=5)

        tk.Label(
            left,
            text="نص الشهادة:",
            font=FONT,
            bg=BG2,
            fg=TEXT_DIM,
        ).pack(anchor="e", padx=12)

        self.testimony_box = scrolledtext.ScrolledText(
            left,
            font=FONT,
            bg=BG3,
            fg=TEXT,
            insertbackground=TEXT,
            relief="flat",
            wrap="word",
            height=8,
        )
        self.testimony_box.pack(fill="x", padx=12, pady=(2, 10))

        self.add_btn = tk.Button(
            left,
            text="+ إضافة الشاهد",
            font=FONT_B,
            bg=ACCENT,
            fg="white",
            relief="flat",
            activebackground="#3a6fd8",
            cursor="hand2",
            command=self._add_witness,
        )
        self.add_btn.pack(fill="x", padx=12, pady=(0, 8), ipady=6)

        ttk.Separator(left, orient="horizontal").pack(fill="x", padx=12, pady=6)

        tk.Label(
            left,
            text="الشهود المضافون:",
            font=FONT_B,
            bg=BG2,
            fg=TEXT,
        ).pack(anchor="e", padx=12)

        list_frame = tk.Frame(left, bg=BG2)
        list_frame.pack(fill="both", expand=True, padx=12, pady=4)

        self.witness_list = tk.Listbox(
            list_frame,
            font=FONT,
            bg=BG3,
            fg=TEXT,
            selectbackground=ACCENT,
            relief="flat",
            activestyle="none",
        )
        self.witness_list.pack(side="right", fill="both", expand=True)

        sb = ttk.Scrollbar(list_frame, orient="vertical", command=self.witness_list.yview)
        sb.pack(side="left", fill="y")
        self.witness_list.configure(yscrollcommand=sb.set)

        del_btn = tk.Button(
            left,
            text="حذف المحدد",
            font=FONT,
            bg=BG3,
            fg=RED,
            relief="flat",
            activebackground=BG,
            cursor="hand2",
            command=self._delete_witness,
        )
        del_btn.pack(fill="x", padx=12, pady=(4, 4), ipady=4)

        self.analyze_btn = tk.Button(
            left,
            text="تحليل الشهادات",
            font=FONT_B,
            bg=GREEN,
            fg="white",
            relief="flat",
            activebackground="#3a8f60",
            cursor="hand2",
            command=self._run_analysis,
            state="disabled",
        )
        self.analyze_btn.pack(fill="x", padx=12, pady=(4, 12), ipady=8)

    def _build_right(self, parent):
        right = tk.Frame(parent, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        tk.Label(
            right,
            text="نتائج التحليل",
            font=FONT_H,
            bg=BG,
            fg=TEXT,
        ).pack(anchor="e", pady=(4, 6))

        self.results_box = scrolledtext.ScrolledText(
            right,
            font=("Segoe UI", 10),
            bg=BG2,
            fg=TEXT,
            insertbackground=TEXT,
            relief="flat",
            wrap="word",
            state="disabled",
        )
        self.results_box.pack(fill="both", expand=True)

        self.results_box.tag_config("title", foreground=ACCENT, font=FONT_H)
        self.results_box.tag_config("section", foreground=ACCENT, font=FONT_B)
        self.results_box.tag_config("red", foreground=RED)
        self.results_box.tag_config("orange", foreground=ORANGE)
        self.results_box.tag_config("green", foreground=GREEN)
        self.results_box.tag_config("yellow", foreground=YELLOW)
        self.results_box.tag_config("dim", foreground=TEXT_DIM)
        self.results_box.tag_config("bold", font=FONT_B)

        self._write_placeholder()

    def _write_placeholder(self):
        self._clear_results()
        self._write("ConsistencyAi\n", "title")
        self._write(
            "أضف شهادات الشهود من اللوحة اليمنى ثم اضغط \"تحليل الشهادات\"\n\n",
            "dim",
        )
        self._write("الحد الأدنى: شاهدان لبدء التحليل\n", "dim")

    def _clear_results(self):
        self.results_box.configure(state="normal")
        self.results_box.delete("1.0", "end")

    def _write(self, text: str, tag: str = ""):
        self.results_box.configure(state="normal")
        if tag:
            self.results_box.insert("end", text, tag)
        else:
            self.results_box.insert("end", text)
        self.results_box.configure(state="disabled")
        self.results_box.see("end")

    def _write_line(self, text: str = "", tag: str = ""):
        self._write(text + "\n", tag)

    def _write_sep(self, char="-", width=55):
        self._write(char * width + "\n", "dim")

    def _add_witness(self):
        name = self.name_var.get().strip()
        testimony = self.testimony_box.get("1.0", "end").strip()

        if not name:
            messagebox.showwarning("تنبيه", "أدخل اسم الشاهد")
            return
        if not testimony:
            messagebox.showwarning("تنبيه", "أدخل نص الشهادة")
            return
        if name in self.witnesses:
            messagebox.showwarning("تنبيه", f"الشاهد '{name}' موجود مسبقًا")
            return

        self.witnesses[name] = testimony
        self.witness_list.insert("end", f"  {name}")
        self.testimony_box.delete("1.0", "end")
        self.witness_counter += 1
        self.name_var.set(f"شاهد {self.witness_counter}")

        if len(self.witnesses) >= 2 and _engine_ready.is_set():
            self.analyze_btn.configure(state="normal")

        self._write_line(f"تمت الإضافة: {name}", "green")

    def _delete_witness(self):
        sel = self.witness_list.curselection()
        if not sel:
            return
        idx = sel[0]
        name = self.witness_list.get(idx).strip()
        self.witness_list.delete(idx)
        self.witnesses.pop(name, None)

        if len(self.witnesses) < 2:
            self.analyze_btn.configure(state="disabled")

    def _run_analysis(self):
        if not _engine_ready.is_set():
            messagebox.showinfo("انتظر", "النماذج لم تنتهِ من التحميل بعد")
            return
        if len(self.witnesses) < 2:
            messagebox.showwarning("تنبيه", "يجب إضافة شاهدين على الأقل")
            return

        self.analyze_btn.configure(state="disabled", text="جارٍ التحليل...")
        self.status_lbl.configure(text="جارٍ التحليل...", fg=YELLOW)
        self._clear_results()
        self._write_line("جارٍ تحليل الشهادات...\n", "dim")

        thread = threading.Thread(target=self._analysis_thread, daemon=True)
        thread.start()

    def _analysis_thread(self):
        try:
            report = _analyze_case(self.witnesses, debug=True)
            self.after(0, lambda: self._show_results(report))
        except Exception as exc:
            self.after(0, lambda: self._show_error(str(exc)))

    def _show_error(self, msg: str):
        self._clear_results()
        self._write_line("حدث خطأ أثناء التحليل:", "red")
        self._write_line(msg, "dim")
        self.analyze_btn.configure(state="normal", text="تحليل الشهادات")
        self.status_lbl.configure(text="خطأ", fg=RED)

    def _show_results(self, report: dict):
        self._clear_results()
        s = report["summary"]

        self._write_line("نتائج تحليل القضية\n", "title")

        self._write_line("الملخص", "section")
        self._write_sep()
        self._write(f"  عدد الشهود:            {s['total_witnesses']}\n")
        self._write(f"  إجمالي الادعاءات:      {s['total_claims']}\n")
        self._write(f"  الأزواج المحللة:       {s['total_pairs']}\n\n")
        self._write(f"  تناقضات مؤكدة:         {s['contradictions']}\n", "red" if s["contradictions"] else "")
        self._write(f"  تناقضات محتملة:        {s['possible']}\n", "orange" if s["possible"] else "")
        self._write(f"  نقاط اتفاق:            {s['agreements']}\n\n", "green" if s["agreements"] else "")

        o = report["outlier"]
        self._write_line("الشاهد الأكثر اختلافًا عن باقي الشهادات", "section")
        self._write_sep()
        self._write(f"  {o['witness_id']}\n", "bold")
        if o["is_significant"]:
            self._write(f"  فارق واضح عن باقي الشهود\n", "orange")

        contradictions = report.get("contradictions", [])
        self._write_line(f"\nالتناقضات المؤكدة ({len(contradictions)})", "section")
        self._write_sep()
        if not contradictions:
            self._write_line("  لا توجد تناقضات مؤكدة.", "green")
        else:
            for i, result in enumerate(contradictions, 1):
                axis = AXIS_LABELS.get(result["axis"], result["axis"])
                severity = result["final"].get("severity", "")
                color = SEVERITY_COLORS.get(severity, "")
                self._write(f"\n  [{i}] ", "bold")
                self._write(f"{severity}  ", color)
                self._write(f"|  {axis}  |  {result['witness_a']} <-> {result['witness_b']}\n", "bold")
                self._write(f"      {result['witness_a']}: ", "dim")
                self._write(f"\"{result['claim_a']['text']}\"\n")
                self._write(f"      {result['witness_b']}: ", "dim")
                self._write(f"\"{result['claim_b']['text']}\"\n")
                for reason in result["rule"].get("reasons", []):
                    self._write(f"      - {reason}\n", "yellow")

        possible = report.get("possible", [])
        if possible:
            self._write_line(f"\nالتناقضات المحتملة ({len(possible)})", "section")
            self._write_sep()
            for i, result in enumerate(possible, 1):
                axis = AXIS_LABELS.get(result["axis"], result["axis"])
                self._write(
                    f"\n  [{i}] {axis}  |  {result['witness_a']} <-> {result['witness_b']}\n",
                    "orange",
                )
                self._write(f"      {result['witness_a']}: \"{result['claim_a']['text']}\"\n")
                self._write(f"      {result['witness_b']}: \"{result['claim_b']['text']}\"\n")

        agreements = report.get("agreements", [])
        if agreements:
            self._write_line(f"\nنقاط الاتفاق ({len(agreements)})", "section")
            self._write_sep()
            for result in agreements:
                axis = AXIS_LABELS.get(result["axis"], result["axis"])
                self._write(f"  [{axis}]  {result['witness_a']} <-> {result['witness_b']}\n", "green")
                self._write(f"      {result['witness_a']}: \"{result['claim_a']['text']}\"\n", "dim")
                self._write(f"      {result['witness_b']}: \"{result['claim_b']['text']}\"\n", "dim")

        try:
            paths = _generate_report(report, case_id="CASE-001", print_report=False, save=True)
            self._write_line(f"\n\nتم الحفظ في: {paths.get('text', '')}", "dim")
        except Exception:
            pass

        self._write_line("\n\nملخص القضية", "section")
        self._write_sep()
        self.status_lbl.configure(text="جارٍ إنشاء الملخص...", fg=YELLOW)
        threading.Thread(target=self._summary_thread, args=(report,), daemon=True).start()

    def _summary_thread(self, report: dict):
        try:
            from model2.case_summarizer import generate_case_summary
            summary = generate_case_summary(report)
        except Exception as e:
            summary = f"خطأ في إنشاء الملخص: {e}"
        self.after(0, lambda: self._show_summary(summary))

    def _show_summary(self, summary: str):
        self._write_line(summary)
        self.analyze_btn.configure(state="normal", text="تحليل الشهادات")
        self.status_lbl.configure(text="اكتمل التحليل", fg=GREEN)

    def _start_loading(self):
        thread = threading.Thread(target=self._load_thread, daemon=True)
        thread.start()
        self._check_loading()

    def _load_thread(self):
        _load_models()

    def _check_loading(self):
        if _engine_ready.is_set():
            self.status_lbl.configure(text="النماذج جاهزة", fg=GREEN)
            if len(self.witnesses) >= 2:
                self.analyze_btn.configure(state="normal")
        else:
            self.after(500, self._check_loading)


if __name__ == "__main__":
    app = App()
    app.mainloop()
