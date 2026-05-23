import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
import os
from googletrans import Translator

# ── Language list (name, display script, Google lang code) ────────────────────
LANGUAGES = [
    ("Hindi",        "हिन्दी",           "hi"),
    ("Tamil",        "தமிழ்",            "ta"),
    ("Telugu",       "తెలుగు",           "te"),
    ("Kannada",      "ಕನ್ನಡ",            "kn"),
    ("Malayalam",    "മലയാളം",           "ml"),
    ("Marathi",      "मराठी",            "mr"),
    ("Bengali",      "বাংলা",            "bn"),
    ("Gujarati",     "ગુજરાતી",          "gu"),
    ("Punjabi",      "ਪੰਜਾਬੀ",           "pa"),
    ("Odia",         "ଓଡ଼ିଆ",             "or"),
    ("Urdu",         "اردو",             "ur"),
    ("Assamese",     "অসমীয়া",          "as"),
    ("Sanskrit",     "संस्कृतम्",        "sa"),
    ("English (US)", "American English",  "en"),
    ("English (UK)", "British English",   "en"),
    ("Japanese",     "日本語",            "ja"),
    ("Russian",      "Русский",          "ru"),
]

MAX_CHARS = 5000   # googletrans works best under 5000 chars per call


class TranslatorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Text File Translator  —  Free (Google Translate)")
        self.resizable(True, True)
        self.minsize(820, 580)
        self.configure(bg="#F5F4F0")

        self.file_path = tk.StringVar(value="")
        self.file_content = ""
        self._lang_name = ""
        self._lang_code = ""

        self._build_ui()

    # ── UI ─────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        PAD = 14

        # title bar
        title_frame = tk.Frame(self, bg="#3C3489", pady=10)
        title_frame.pack(fill="x")
        tk.Label(title_frame, text="🌐  Text File Translator",
                 font=("Segoe UI", 16, "bold"),
                 fg="white", bg="#3C3489").pack(side="left", padx=PAD)
        tk.Label(title_frame,
                 text="powered by Google Translate  •  free, no API key needed",
                 font=("Segoe UI", 9), fg="#B0AAEE",
                 bg="#3C3489").pack(side="left")

        # file picker
        file_frame = tk.Frame(self, bg="#F5F4F0", pady=8)
        file_frame.pack(fill="x", padx=PAD)
        tk.Label(file_frame, text="Text File:", font=("Segoe UI", 9, "bold"),
                 bg="#F5F4F0").pack(side="left")
        tk.Entry(file_frame, textvariable=self.file_path, state="readonly",
                 width=58, font=("Segoe UI", 9)).pack(side="left", padx=6)
        tk.Button(file_frame, text="Browse…", command=self._browse,
                  font=("Segoe UI", 9), bg="#534AB7", fg="white",
                  relief="flat", padx=10, cursor="hand2").pack(side="left")

        # language grid
        lang_outer = tk.LabelFrame(self, text=" Select Target Language ",
                                   font=("Segoe UI", 9, "bold"),
                                   bg="#F5F4F0", fg="#333", bd=1, relief="groove")
        lang_outer.pack(fill="x", padx=PAD, pady=4)

        canvas = tk.Canvas(lang_outer, bg="#F5F4F0",
                           highlightthickness=0, height=115)
        sb = ttk.Scrollbar(lang_outer, orient="horizontal",
                           command=canvas.xview)
        canvas.configure(xscrollcommand=sb.set)
        sb.pack(side="bottom", fill="x")
        canvas.pack(fill="both", expand=True)

        btn_frame = tk.Frame(canvas, bg="#F5F4F0")
        canvas.create_window((0, 0), window=btn_frame, anchor="nw")

        self.lang_buttons = {}
        cols = 9
        for i, (lang, script, code) in enumerate(LANGUAGES):
            r, c = divmod(i, cols)
            btn = tk.Button(
                btn_frame,
                text=f"{lang}\n{script}",
                font=("Segoe UI", 8),
                width=13, height=2,
                relief="flat", bd=1,
                bg="white", fg="#222",
                activebackground="#EEEDFE",
                cursor="hand2",
                command=lambda l=lang, co=code: self._select_lang(l, co)
            )
            btn.grid(row=r, column=c, padx=3, pady=3)
            self.lang_buttons[lang] = btn

        btn_frame.update_idletasks()
        canvas.config(scrollregion=canvas.bbox("all"))

        # selected language indicator
        self.sel_label_var = tk.StringVar(value="No language selected")
        tk.Label(self, textvariable=self.sel_label_var,
                 font=("Segoe UI", 9, "italic"),
                 fg="#534AB7", bg="#F5F4F0").pack(anchor="w", padx=PAD)

        # translate button
        self.translate_btn = tk.Button(
            self, text="⟳  Translate",
            font=("Segoe UI", 11, "bold"),
            bg="#534AB7", fg="white",
            activebackground="#3C3489", activeforeground="white",
            relief="flat", padx=20, pady=6,
            cursor="hand2", state="disabled",
            command=self._start_translation
        )
        self.translate_btn.pack(pady=(6, 8))

        # text panels
        panels = tk.Frame(self, bg="#F5F4F0")
        panels.pack(fill="both", expand=True, padx=PAD, pady=(0, 4))
        panels.columnconfigure(0, weight=1)
        panels.columnconfigure(1, weight=1)
        panels.rowconfigure(1, weight=1)

        tk.Label(panels, text="Original", font=("Segoe UI", 9, "bold"),
                 bg="#F5F4F0").grid(row=0, column=0, sticky="w")
        tk.Label(panels, text="Translation", font=("Segoe UI", 9, "bold"),
                 bg="#F5F4F0").grid(row=0, column=1, sticky="w", padx=(8, 0))

        self.original_box = scrolledtext.ScrolledText(
            panels, font=("Segoe UI", 10), wrap="word",
            state="disabled", bg="white", relief="flat",
            bd=1, highlightbackground="#CCC", highlightthickness=1)
        self.original_box.grid(row=1, column=0, sticky="nsew")

        self.translated_box = scrolledtext.ScrolledText(
            panels, font=("Segoe UI", 10), wrap="word",
            state="disabled", bg="#FAFAF8", relief="flat",
            bd=1, highlightbackground="#CCC", highlightthickness=1)
        self.translated_box.grid(row=1, column=1, sticky="nsew", padx=(8, 0))

        # bottom bar
        bottom = tk.Frame(self, bg="#E8E6E0")
        bottom.pack(fill="x", side="bottom")

        tk.Button(bottom, text="📋  Copy Translation",
                  font=("Segoe UI", 9),
                  bg="#E8E6E0", fg="#333", relief="flat",
                  cursor="hand2",
                  command=self._copy_translation).pack(
            side="right", padx=PAD, pady=3)

        self.status_var = tk.StringVar(
            value="Ready — open a .txt file to begin.")
        tk.Label(bottom, textvariable=self.status_var,
                 font=("Segoe UI", 8), fg="#666",
                 bg="#E8E6E0", anchor="w").pack(
            side="left", padx=PAD, pady=3)

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _browse(self):
        path = filedialog.askopenfilename(
            title="Select a text file",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
        except Exception as e:
            messagebox.showerror("Error", f"Could not read file:\n{e}")
            return

        self.file_path.set(path)
        self.file_content = content
        self._set_text(self.original_box, content)
        self._set_text(self.translated_box, "")
        self.status_var.set(
            f"Loaded: {os.path.basename(path)}  |  {len(content):,} characters")
        self._check_ready()

    def _select_lang(self, lang, code):
        for name, btn in self.lang_buttons.items():
            btn.config(bg="white", fg="#222", relief="flat")
        self.lang_buttons[lang].config(
            bg="#EEEDFE", fg="#3C3489", relief="solid")
        self._lang_name = lang
        self._lang_code = code
        self.sel_label_var.set(f"Selected: {lang}")
        self._check_ready()

    def _check_ready(self):
        ready = bool(self.file_content and self._lang_name)
        self.translate_btn.config(
            state="normal" if ready else "disabled")

    def _set_text(self, widget, text):
        widget.config(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.config(state="disabled")

    def _copy_translation(self):
        text = self.translated_box.get("1.0", "end").strip()
        if text:
            self.clipboard_clear()
            self.clipboard_append(text)
            self.status_var.set("Translation copied to clipboard.")

    # ── Translation ───────────────────────────────────────────────────────────
    def _start_translation(self):
        self.translate_btn.config(state="disabled", text="Translating…")
        self.status_var.set("Translating, please wait…")
        self._set_text(self.translated_box, "")
        threading.Thread(target=self._do_translate, daemon=True).start()

    def _do_translate(self):
        try:
            text = self.file_content

            # split text into chunks on paragraph boundaries
            chunks = []
            if len(text) > MAX_CHARS:
                paragraphs = text.split("\n\n")
                current = ""
                for para in paragraphs:
                    if len(current) + len(para) + 2 <= MAX_CHARS:
                        current += para + "\n\n"
                    else:
                        if current:
                            chunks.append(current.strip())
                        if len(para) > MAX_CHARS:
                            for i in range(0, len(para), MAX_CHARS):
                                chunks.append(para[i:i + MAX_CHARS])
                        else:
                            current = para + "\n\n"
                if current.strip():
                    chunks.append(current.strip())

                # cap at 4 chunks to avoid hammering the free service
                truncated = len(chunks) > 4
                if truncated:
                    chunks = chunks[:4]
            else:
                chunks = [text]
                truncated = False

            translator = Translator()
            translated_parts = []
            for idx, chunk in enumerate(chunks):
                self.after(
                    0, self.status_var.set,
                    f"Translating chunk {idx + 1} of {len(chunks)}…")
                result = translator.translate(chunk, dest=self._lang_code)
                translated_parts.append(result.text)

            final = "\n\n".join(translated_parts)
            if truncated:
                final += (
                    f"\n\n[Note: file was very long — only the first "
                    f"~{MAX_CHARS * 4:,} characters were translated]"
                )

            self.after(0, self._on_success, final)

        except Exception as e:
            self.after(0, self._on_error, str(e))

    def _on_success(self, result):
        self._set_text(self.translated_box, result)
        self.translate_btn.config(state="normal", text="⟳  Translate")
        self.status_var.set(
            f"Done — translated to {self._lang_name}  "
            f"|  {len(result):,} characters")

    def _on_error(self, msg):
        messagebox.showerror(
            "Translation Error",
            f"Translation failed:\n\n{msg}\n\n"
            "Tips:\n"
            "• Make sure you have an internet connection\n"
            "• Try: pip install googletrans==4.0.0rc1"
        )
        self.translate_btn.config(state="normal", text="⟳  Translate")
        self.status_var.set("Error during translation.")


if __name__ == "__main__":
    app = TranslatorApp()
    app.mainloop()