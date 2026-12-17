# -*- coding: utf-8 -*-
"""Пользовательский интерфейс модуля контроля качества изображения лица.

Запуск: python app.py [путь_к_изображению]
"""
from __future__ import annotations

import json
import os
import sys
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox, ttk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PIL import Image, ImageTk

from faceqc import evaluate, get_profile, load_image, save_result, to_json
from faceqc.detect import detect_faces

APP_DIR = os.path.dirname(os.path.abspath(__file__))
STATUS_LABEL = {"ok": "в норме", "warn": "предупреждение", "fail": "нарушено",
                "unknown": "не измерено"}
STATUS_TAG = {"ok": "ok", "warn": "warn", "fail": "fail", "unknown": "unknown"}
VERDICT_COLOR = {"pass": "#226b3a", "warn": "#a86a08", "fail": "#b02828"}

# Кегль интерфейса в пунктах и число видимых строк таблицы/строк блока причин.
# Значения по умолчанию дают обычное окно 1280x820; для печатных снимков
# (make_screens.py) кегль увеличивается, а геометрия пересчитывается от него.
UI_PT = float(os.environ.get("FACEQC_UI_PT", "10"))
UI_ROWS = int(os.environ.get("FACEQC_UI_ROWS", "13"))
UI_TEXT_LINES = int(os.environ.get("FACEQC_UI_TEXT", "9"))


class QualityApp(tk.Tk):
    def __init__(self, image_path: str | None = None):
        super().__init__()
        # масштаб шрифтов Tk (пикселей на пункт); задаётся до создания виджетов
        tk_scaling = os.environ.get("FACEQC_TK_SCALING")
        if tk_scaling:
            self.tk.call("tk", "scaling", float(tk_scaling))
        # масштаб геометрии относительно исходной вёрстки (10 pt, 100 % DPI)
        scale = float(self.tk.call("tk", "scaling")) / (96.0 / 72.0)
        self.pt = UI_PT
        self.k = (UI_PT / 10.0) * scale
        self.base_font = tkfont.Font(root=self, family="Segoe UI", size=self._f(10))
        self.head_font = tkfont.Font(root=self, family="Segoe UI Semibold",
                                     size=self._f(10))
        self.title("Контроль качества изображения лица — модуль проверки")
        win_w = int(os.environ.get("FACEQC_WIN_W", "1280"))
        win_h = int(os.environ.get("FACEQC_WIN_H", "900"))
        self.geometry(f"{self.px(win_w)}x{self.px(win_h)}")
        self.minsize(self.px(640), self.px(420))
        self.configure(bg="#f2f4f7")
        self.profile_code = "registration"
        self.profile = get_profile(self.profile_code)
        self.image_path: str | None = None
        self.rgb = None
        self.report = None
        self.faces = []
        self._photo = None
        self._col_min = {}
        self._build_style()
        self._build_ui()
        if image_path:
            self.load_image(image_path)

    # ------------------------------------------------------------- геометрия
    def px(self, value: float) -> int:
        """Пересчёт «обычных» пикселей вёрстки в пиксели текущего кегля."""
        return int(round(value * self.k))

    def _f(self, base_pt: float) -> int:
        """Кегль в пунктах, пропорциональный базовому кеглю интерфейса."""
        return max(7, int(round(base_pt * UI_PT / 10.0)))

    # ------------------------------------------------------------- оформление
    def _build_style(self):
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        pad = (self.px(10), self.px(6))
        st.configure(".", font=("Segoe UI", self._f(10)), background="#f2f4f7")
        st.configure("TFrame", background="#f2f4f7")
        st.configure("Card.TFrame", background="#ffffff", relief="flat")
        st.configure("TLabel", background="#f2f4f7")
        st.configure("Card.TLabel", background="#ffffff")
        st.configure("H1.TLabel", font=("Segoe UI Semibold", self._f(15)),
                     background="#f2f4f7")
        st.configure("Verdict.TLabel", font=("Segoe UI Semibold", self._f(17)),
                     background="#ffffff")
        st.configure("TButton", padding=pad)
        st.configure("Treeview", rowheight=self.base_font.metrics("linespace")
                     + self.px(6), background="#ffffff", fieldbackground="#ffffff",
                     font=self.base_font)
        st.configure("Treeview.Heading", font=self.head_font)

    def _build_ui(self):
        top = ttk.Frame(self, padding=(self.px(14), self.px(10), self.px(14), self.px(6)))
        top.pack(fill="x")
        ttk.Label(top, text="Модуль контроля качества изображения лица",
                  style="H1.TLabel").pack(anchor="w")
        prow = ttk.Frame(top)
        prow.pack(fill="x", pady=(self.px(4), 0))
        ttk.Label(prow, text="профиль требований:").pack(side="left")
        self.profile_var = tk.StringVar(value="Регистрация")
        self.profile_box = ttk.Combobox(prow, textvariable=self.profile_var,
                                        state="readonly", width=18,
                                        font=self.base_font,
                                        values=["Регистрация", "Верификация", "Предпросмотр"])
        self.profile_box.pack(side="left", padx=(self.px(6), 0))
        self.profile_box.bind("<<ComboboxSelected>>", self.on_profile_change)

        body = ttk.Frame(self, padding=(self.px(3), 0, self.px(3), self.px(8)))
        body.pack(fill="both", expand=True)

        right = ttk.Frame(body, style="Card.TFrame", padding=self.px(6))
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        left = ttk.Frame(body, style="Card.TFrame", padding=self.px(2))
        left.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(left, bg="#e9ecf1", highlightthickness=0,
                                width=self.px(120), height=self.px(200))
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.render_preview())

        self.verdict_label = ttk.Label(right, text="Изображение не загружено",
                                       style="Verdict.TLabel", foreground="#555555")
        self.verdict_label.pack(anchor="w")
        self.iqs_label = ttk.Label(right, text="", style="Card.TLabel",
                                   foreground="#444444", font=self.base_font)
        self.iqs_label.pack(anchor="w", pady=(self.px(2), self.px(8)))

        btns = ttk.Frame(right, style="Card.TFrame")
        btns.pack(fill="x", pady=(0, self.px(8)))
        for text, cmd in (("Открыть изображение", self.open_file),
                          ("Проверить", self.run_check),
                          ("Сохранить разметку", self.save_marked)):
            ttk.Button(btns, text=text, command=cmd,
                       padding=(self.px(10), self.px(6))).pack(side="left",
                                                               padx=(0, self.px(6)))

        cols = ("metric", "value", "rule", "status")
        heads = (("metric", "Показатель"), ("value", "Значение"),
                 ("rule", "Требование"), ("status", "Статус"))
        self.tree = ttk.Treeview(right, columns=cols, show="headings",
                                 height=UI_ROWS)
        self._col_base = {"metric": 190, "value": 90, "rule": 95, "status": 95}
        self._col_head = dict(heads)
        for c, t in heads:
            self.tree.heading(c, text=t)
            self.tree.column(c, width=self.px(self._col_base[c]),
                             anchor="w" if c == "metric" else "center",
                             stretch=False)
        self.tree.pack(fill="x", expand=False)
        self.tree.tag_configure("fail", foreground="#b02828")
        self.tree.tag_configure("warn", foreground="#a86a08")
        self.tree.tag_configure("ok", foreground="#226b3a")
        self.tree.bind("<Double-1>", self.edit_threshold)

        ttk.Label(right, text="Причины и рекомендации", style="Card.TLabel",
                  font=self.head_font).pack(anchor="w", pady=(self.px(10), self.px(2)))
        self.text = tk.Text(right, width=1, height=UI_TEXT_LINES, wrap="word",
                            relief="flat", bg="#fbfbfd", font=self.base_font,
                            padx=self.px(8), pady=self.px(6))
        self.text.pack(fill="both", expand=True)
        self.text.configure(state="disabled")

        bar = ttk.Frame(self, padding=(self.px(14), 0, self.px(14), self.px(8)))
        bar.pack(fill="x")
        ttk.Button(bar, text="Экспорт отчёта JSON",
                   command=self.export_json).pack(side="left")
        ttk.Button(bar, text="Экспорт протокола CSV",
                   command=self.export_csv).pack(side="left", padx=self.px(6))
        self.status = ttk.Label(bar, text="Готов к работе", foreground="#555555")
        self.status.pack(side="right")

    def _autosize_tree(self):
        """Ширина колонок по фактической ширине текста (без обрезки)."""
        pad = 8
        total = 0
        for idx, (col, head) in enumerate(self._col_head.items()):
            w = self.head_font.measure(head)
            for item in self.tree.get_children():
                val = self.tree.item(item, "values")
                if idx < len(val):
                    w = max(w, self.base_font.measure(str(val[idx])))
            # ширина не уменьшается между кадрами — вёрстка снимков стабильна
            w = max(w, self._col_min.get(col, 0))
            self._col_min[col] = w
            total += w + pad
            self.tree.column(col, width=w + pad)
        # панель по ширине таблицы: колонки не обрезаются при любом кегле
        panel_w = total + 2 * self.px(6) + 12
        self.tree.master.configure(width=panel_w)
        self.tree.master.pack_propagate(False)
        self.update_idletasks()
        self.minsize(panel_w + 40, 620)

    # ---------------------------------------------------------------- действия
    def on_profile_change(self, _event=None):
        mapping = {"Регистрация": "registration", "Верификация": "verification",
                   "Предпросмотр": "preview"}
        self.profile_code = mapping.get(self.profile_var.get(), "registration")
        self.profile = get_profile(self.profile_code)
        if self.rgb is not None:
            self.run_check()

    def open_file(self):
        path = filedialog.askopenfilename(
            initialdir=os.path.join(APP_DIR, "..", "datasets", "photos"),
            title="Выберите изображение",
            filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
        if path:
            self.load_image(path)

    def load_image(self, path: str):
        try:
            self.rgb = load_image(path)
        except Exception as exc:                      # noqa: BLE001
            messagebox.showerror("Ошибка", f"Не удалось открыть файл:\n{exc}")
            return
        self.image_path = path
        self.status.configure(text=f"Загружено: {os.path.basename(path)}")
        self.run_check()

    def run_check(self):
        if self.rgb is None:
            return
        self.report = evaluate(self.rgb, self.profile)
        self.faces = detect_faces(self.rgb)
        self.refresh_view()

    # ------------------------------------------------------------- отображение
    def refresh_view(self):
        rep = self.report
        self.verdict_label.configure(text=rep["verdict_text"],
                                     foreground=VERDICT_COLOR[rep["verdict"]])
        self.iqs_label.configure(
            text=f"Интегральная оценка качества: {rep['iqs']:.1f} из 100   ·   "
                 f"время обработки {rep['time_ms']:.0f} мс")
        for row in self.tree.get_children():
            self.tree.delete(row)
        for it in rep["items"]:
            self.tree.insert("", "end", values=(it["name"], it["value_text"],
                                                it["threshold_text"], STATUS_LABEL[it["status"]]),
                             tags=(STATUS_TAG[it["status"]],))
        self._autosize_tree()
        lines = []
        if rep["reasons"]:
            lines.append("Причины отказа:")
            lines += ["  • " + r for r in rep["reasons"]]
        if rep["warnings"]:
            lines.append("Замечания:")
            lines += ["  • " + r for r in rep["warnings"]]
        if rep["recommendations"]:
            lines.append("Рекомендации при повторной съёмке:")
            lines += ["  • " + r for r in rep["recommendations"]]
        if not lines:
            lines = ["Замечаний нет: изображение пригодно для биометрической обработки."]
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", "\n".join(lines))
        self.text.configure(state="disabled")
        self.render_preview()

    def render_preview(self):
        if self.rgb is None:
            self.canvas.delete("all")
            self.canvas.create_text(self.canvas.winfo_width() // 2, 200,
                                    text="Загрузите изображение лица", fill="#8a8f98",
                                    font=("Segoe UI", self._f(12)))
            return
        face = self.faces[0] if self.faces else None
        img = save_result_to_image(self.rgb, self.report, face)
        cw, ch = max(200, self.canvas.winfo_width()), max(200, self.canvas.winfo_height())
        iw, ih = img.size
        k = min(cw / iw, ch / ih)
        img = img.resize((max(1, int(iw * k)), max(1, int(ih * k))), Image.LANCZOS)
        self._photo = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._photo)

    # ---------------------------------------------------------------- экспорт
    def export_json(self):
        if not self.report:
            return
        path = filedialog.asksaveasfilename(defaultextension=".json",
                                            filetypes=[("JSON", "*.json")])
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(to_json(self.report, self.image_path or ""))
            self.status.configure(text=f"Отчёт сохранён: {os.path.basename(path)}")

    def export_csv(self):
        if not self.report:
            return
        from faceqc.report import CSV_HEADER, to_csv_row
        path = filedialog.asksaveasfilename(defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv")])
        if path:
            import csv
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f, delimiter=";")
                w.writerow(CSV_HEADER)
                w.writerow(to_csv_row(self.report, os.path.basename(self.image_path or "")))
            self.status.configure(text=f"Протокол сохранён: {os.path.basename(path)}")

    def save_marked(self):
        if not self.rgb or not self.report:
            return
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                            filetypes=[("PNG", "*.png")])
        if path:
            face = self.faces[0] if self.faces else None
            save_result(path, self.rgb, self.report, face)
            self.status.configure(text=f"Разметка сохранена: {os.path.basename(path)}")

    # ------------------------------------------------------- настройка порогов
    def edit_threshold(self, _event=None):
        sel = self.tree.selection()
        if not sel or not self.report:
            return
        name = self.tree.item(sel[0], "values")[0]
        item = next((it for it in self.report["items"] if it["name"] == name), None)
        if item is None:
            return
        ThresholdDialog(self, item)


def save_result_to_image(rgb, report, face):
    from faceqc.visualize import draw_result
    return draw_result(rgb, report, face)


class ThresholdDialog(tk.Toplevel):
    """Диалог настройки пороговых значений выбранного показателя."""

    def __init__(self, master: QualityApp, item: dict):
        super().__init__(master)
        self.title("Настройка критерия качества")
        self.geometry("420x220")
        self.transient(master)
        self.grab_set()
        self.item = item
        self.master_app = master
        rule = item["rule"]
        ttk.Label(self, text=item["name"], font=("Segoe UI Semibold", 12)).pack(pady=(14, 4), padx=16, anchor="w")
        frm = ttk.Frame(self, padding=(16, 4))
        frm.pack(fill="x")
        self.vars = {}
        row = 0
        for field_name, label in self._fields(rule):
            ttk.Label(frm, text=label).grid(row=row, column=0, sticky="w", pady=4)
            var = tk.StringVar(value=f"{rule[field_name]:g}")
            ttk.Entry(frm, textvariable=var, width=12).grid(row=row, column=1, sticky="w", padx=8)
            self.vars[field_name] = var
            row += 1
        ttk.Label(self, text="Двойной щелчок по строке таблицы открывает этот диалог.",
                  foreground="#777777").pack(padx=16, pady=(6, 0), anchor="w")
        btns = ttk.Frame(self, padding=16)
        btns.pack(fill="x")
        ttk.Button(btns, text="Применить", command=self.apply).pack(side="right")
        ttk.Button(btns, text="Отмена", command=self.destroy).pack(side="right", padx=6)

    @staticmethod
    def _fields(rule):
        kind = rule.get("kind")
        if kind == "min":
            return [("fail", "Порог отказа (ниже):"), ("pass", "Порог нормы (выше):")]
        if kind == "max":
            return [("fail", "Порог отказа (выше):"), ("pass", "Порог нормы (ниже):")]
        if kind == "range":
            return [("lo", "Нижняя граница:"), ("hi", "Верхняя граница:")]
        return []

    def apply(self):
        rule = dict(self.item["rule"])
        try:
            for k, var in self.vars.items():
                rule[k] = float(var.get().replace(",", "."))
        except ValueError:
            messagebox.showerror("Ошибка", "Введите числовые значения")
            return
        self.master_app.profile["metrics"][self.item["key"]] = rule
        self.destroy()
        self.master_app.run_check()
        self.master_app.status.configure(text=f"Порог показателя «{self.item['name']}» изменён")


def main():
    app = QualityApp()
    if len(sys.argv)>1:
        app.load_image(sys.argv[1])
    else:
        demo = os.path.join(APP_DIR, "..", "datasets", "photos", "Hopper.jpg")
        if os.path.isfile(demo):
            app.profile_var.set("Предпросмотр")
            app.on_profile_change()
            app.load_image(demo)
    app.mainloop()


if __name__ == "__main__":
    main()
