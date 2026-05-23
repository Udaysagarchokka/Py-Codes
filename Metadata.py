"""
Metadata Cleaner & Editor
Light theme GUI • Adoria-inspired typography (uses Georgia/serif fallback)
Supports: PDF, DOCX, XLSX, PNG, JPG, MP3, MP4
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os, json, datetime

# ── optional deps ──────────────────────────────────────────────────────────────
try:
    from PIL import Image
    PIL_OK = True
except ImportError:
    PIL_OK = False

try:
    import pikepdf
    PIKE_OK = True
except ImportError:
    PIKE_OK = False

try:
    from docx import Document
    DOCX_OK = True
except ImportError:
    DOCX_OK = False

try:
    import openpyxl
    XLSX_OK = True
except ImportError:
    XLSX_OK = False

try:
    from mutagen.mp3 import MP3
    from mutagen.id3 import ID3, TIT2, TPE1, TALB, TDRC, TCON
    MUTAGEN_OK = True
except ImportError:
    MUTAGEN_OK = False

try:
    import piexif
    PIEXIF_OK = True
except ImportError:
    PIEXIF_OK = False

# ── palette ────────────────────────────────────────────────────────────────────
BG        = "#F7F4EF"
PANEL     = "#FFFFFF"
ACCENT    = "#2C5F8A"
ACCENT2   = "#E8F0F7"
BORDER    = "#D6CFC4"
TEXT      = "#1A1A1A"
MUTED     = "#7A7065"
SUCCESS   = "#2E7D52"
WARNING   = "#B85C00"
FONT_HEAD = ("Georgia", 22, "bold")
FONT_SUB  = ("Georgia", 13, "italic")
FONT_LABEL= ("Georgia", 11)
FONT_BODY = ("Georgia", 10)
FONT_BTN  = ("Georgia", 11, "bold")
FONT_MONO = ("Courier", 9)


# ══════════════════════════════════════════════════════════════════════════════
class MetadataApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Metadata Cleaner & Editor")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(820, 660)
        self._center(900, 720)

        self.filepath      = tk.StringVar()
        self.status_var    = tk.StringVar(value="Select a file to begin.")
        self.orig_meta     = {}
        self.entry_widgets = {}

        self._build_ui()

    # ── layout ─────────────────────────────────────────────────────────────────
    def _build_ui(self):
        # ── header ──
        hdr = tk.Frame(self, bg=ACCENT, pady=18)
        hdr.pack(fill="x")
        tk.Label(hdr, text="✦  Metadata Cleaner & Editor",
                 font=FONT_HEAD, bg=ACCENT, fg="white").pack()
        tk.Label(hdr, text="Strip, inspect, and rewrite file metadata — beautifully.",
                 font=FONT_SUB, bg=ACCENT, fg="#C8DCF0").pack(pady=(2, 0))

        # ── file picker ──
        picker = tk.Frame(self, bg=BG, padx=30, pady=18)
        picker.pack(fill="x")

        tk.Label(picker, text="File", font=FONT_LABEL, bg=BG,
                 fg=MUTED).grid(row=0, column=0, sticky="w", padx=(0, 10))

        path_entry = tk.Entry(picker, textvariable=self.filepath,
                              font=FONT_BODY, bg=PANEL, fg=TEXT,
                              relief="flat", bd=0,
                              highlightthickness=1,
                              highlightbackground=BORDER,
                              highlightcolor=ACCENT,
                              width=55)
        path_entry.grid(row=0, column=1, ipady=6, padx=(0, 10))

        self._btn(picker, "Browse…", self._browse).grid(row=0, column=2, padx=(0, 8))
        self._btn(picker, "Load Metadata", self._load_metadata,
                  primary=True).grid(row=0, column=3)

        picker.columnconfigure(1, weight=1)

        # ── separator ──
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=30)

        # ── main body ──
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=30, pady=16)
        body.columnconfigure(0, weight=1, minsize=300)
        body.columnconfigure(1, weight=1, minsize=300)
        body.rowconfigure(1, weight=1)

        # left panel — original
        tk.Label(body, text="Current Metadata", font=("Georgia", 12, "bold"),
                 bg=BG, fg=ACCENT).grid(row=0, column=0, sticky="w", pady=(0, 6))
        self.orig_box = self._scrolled_text(body)
        self.orig_box.grid(row=1, column=0, sticky="nsew", padx=(0, 12))

        # right panel — editor
        tk.Label(body, text="New Metadata  (editable)", font=("Georgia", 12, "bold"),
                 bg=BG, fg=ACCENT).grid(row=0, column=1, sticky="w", pady=(0, 6))
        self.edit_frame_outer = tk.Frame(body, bg=PANEL,
                                         highlightthickness=1,
                                         highlightbackground=BORDER)
        self.edit_frame_outer.grid(row=1, column=1, sticky="nsew")
        self._build_edit_panel()

        # ── action bar ──
        bar = tk.Frame(self, bg=ACCENT2, padx=30, pady=14)
        bar.pack(fill="x", side="bottom")

        self._btn(bar, "🗑  Strip All Metadata", self._strip_metadata,
                  danger=True).pack(side="left")
        self._btn(bar, "✎  Apply New Metadata", self._apply_metadata,
                  primary=True).pack(side="left", padx=(12, 0))

        tk.Label(bar, textvariable=self.status_var,
                 font=FONT_BODY, bg=ACCENT2, fg=MUTED,
                 wraplength=460, justify="left").pack(side="left", padx=20)

        self._btn(bar, "Export Report", self._export_report).pack(side="right")

    def _build_edit_panel(self):
        """Scrollable form inside the right panel."""
        canvas = tk.Canvas(self.edit_frame_outer, bg=PANEL,
                           highlightthickness=0, bd=0)
        vsb = ttk.Scrollbar(self.edit_frame_outer, orient="vertical",
                             command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        self.edit_frame = tk.Frame(canvas, bg=PANEL)
        self.canvas_window = canvas.create_window((0, 0), window=self.edit_frame,
                                                   anchor="nw")
        self.edit_frame.bind("<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>",
            lambda e: canvas.itemconfig(self.canvas_window, width=e.width))
        canvas.bind_all("<MouseWheel>",
            lambda e: canvas.yview_scroll(-1*(e.delta//120), "units"))
        self._edit_canvas = canvas

        tk.Label(self.edit_frame, text="Load a file to populate fields.",
                 font=FONT_BODY, bg=PANEL, fg=MUTED, pady=20).pack()

    # ── helpers ────────────────────────────────────────────────────────────────
    def _btn(self, parent, text, cmd, primary=False, danger=False):
        if danger:
            bg, fg, abg = "#FFF0EC", WARNING, "#FDDDD3"
        elif primary:
            bg, fg, abg = ACCENT, "white", "#1D4A6E"
        else:
            bg, fg, abg = PANEL, ACCENT, ACCENT2
        b = tk.Button(parent, text=text, command=cmd,
                      font=FONT_BTN, bg=bg, fg=fg,
                      relief="flat", bd=0,
                      padx=14, pady=7, cursor="hand2",
                      activebackground=abg, activeforeground=fg)
        b.bind("<Enter>", lambda e: b.config(bg=abg))
        b.bind("<Leave>", lambda e: b.config(bg=bg))
        return b

    def _scrolled_text(self, parent):
        frame = tk.Frame(parent, bg=PANEL,
                         highlightthickness=1, highlightbackground=BORDER)
        txt = tk.Text(frame, font=FONT_MONO, bg=PANEL, fg=TEXT,
                      relief="flat", bd=0, padx=10, pady=10,
                      wrap="word", state="disabled",
                      selectbackground=ACCENT2)
        vsb = ttk.Scrollbar(frame, command=txt.yview)
        txt.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        txt.pack(side="left", fill="both", expand=True)
        frame._txt = txt
        return frame

    def _set_text(self, widget_frame, content):
        t = widget_frame._txt
        t.config(state="normal")
        t.delete("1.0", "end")
        t.insert("end", content)
        t.config(state="disabled")

    def _set_meta_text(self, widget_frame, meta):
        """Render all metadata: editable keys in green, read-only in muted."""
        t = widget_frame._txt
        t.config(state="normal")
        t.delete("1.0", "end")
        t.tag_configure("key_green", foreground="#1A7A3C", font=("Courier", 9, "bold"))
        t.tag_configure("val_green", foreground="#1A7A3C", font=("Courier", 9))
        t.tag_configure("key_grey",  foreground=MUTED,     font=FONT_MONO)
        t.tag_configure("val_grey",  foreground=TEXT,       font=FONT_MONO)
        t.tag_configure("leg_g",     foreground="#1A7A3C", font=("Georgia", 9, "bold"))
        t.tag_configure("leg_r",     foreground=MUTED,     font=("Georgia", 9))
        # legend
        t.insert("end", "  ● ", "leg_g")
        t.insert("end", "editable   ", "leg_g")
        t.insert("end", "● ", "leg_r")
        t.insert("end", "read-only\n\n", "leg_r")
        if not meta:
            t.insert("end", "  (no metadata found)", "val_grey")
        else:
            for k, v in meta.items():
                is_edit = k in self.EDITABLE_KEYS
                t.insert("end", f"  {k:<26}", "key_green" if is_edit else "key_grey")
                t.insert("end", f" {v}\n",    "val_green" if is_edit else "val_grey")
        t.config(state="disabled")

    def _center(self, w, h):
        self.update_idletasks()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

    def _set_status(self, msg, color=MUTED):
        self.status_var.set(msg)

    # ── file ops ───────────────────────────────────────────────────────────────
    def _browse(self):
        types = [
            ("All supported", "*.pdf *.docx *.xlsx *.png *.jpg *.jpeg *.mp3 *.mp4"),
            ("PDF",  "*.pdf"), ("Word", "*.docx"), ("Excel", "*.xlsx"),
            ("Image","*.png *.jpg *.jpeg"), ("Audio","*.mp3"),
            ("All files","*.*"),
        ]
        p = filedialog.askopenfilename(filetypes=types)
        if p:
            self.filepath.set(p)

    def _load_metadata(self):
        path = self.filepath.get().strip()
        if not path or not os.path.exists(path):
            messagebox.showerror("Error", "Please select a valid file first.")
            return
        ext = os.path.splitext(path)[1].lower()
        try:
            meta = self._read_meta(path, ext)
        except Exception as ex:
            messagebox.showerror("Read Error", str(ex))
            return

        self.orig_meta = meta
        # display original with colour coding
        self._set_meta_text(self.orig_box, meta)
        # build editor
        self._populate_editor(meta)
        self._set_status(f"Loaded {os.path.basename(path)}  •  {len(meta)} field(s) found.", SUCCESS)

    def _read_meta(self, path, ext):
        meta = {}
        # ── file system info always available ──
        stat = os.stat(path)
        meta["File Size"]     = f"{stat.st_size:,} bytes"
        meta["Last Modified"] = datetime.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")

        if ext == ".pdf" and PIKE_OK:
            with pikepdf.open(path) as pdf:
                for k, v in pdf.docinfo.items():
                    meta[str(k).lstrip("/")] = str(v)

        elif ext == ".docx" and DOCX_OK:
            doc = Document(path)
            cp  = doc.core_properties
            for attr in ["author","title","subject","description","keywords",
                         "category","last_modified_by","revision","created","modified"]:
                val = getattr(cp, attr, None)
                if val:
                    meta[attr.replace("_"," ").title()] = str(val)

        elif ext == ".xlsx" and XLSX_OK:
            wb = openpyxl.load_workbook(path, read_only=True)
            cp = wb.properties
            for attr in ["creator","title","subject","description","keywords",
                         "category","lastModifiedBy","created","modified"]:
                val = getattr(cp, attr, None)
                if val:
                    meta[attr] = str(val)

        elif ext in (".png", ".jpg", ".jpeg") and PIL_OK:
            img = Image.open(path)
            meta["Format"] = img.format or ext[1:].upper()
            meta["Mode"]   = img.mode
            meta["Size"]   = f"{img.width} × {img.height} px"
            # read raw EXIF via piexif if available
            if PIEXIF_OK and ext in (".jpg", ".jpeg"):
                try:
                    exif_dict = piexif.load(path)
                    zeroth = exif_dict.get("0th", {})
                    # map piexif tag IDs → friendly names for editable fields
                    EDITABLE_EXIF = {
                        piexif.ImageIFD.Artist:          "EXIF: Artist",
                        piexif.ImageIFD.Copyright:       "EXIF: Copyright",
                        piexif.ImageIFD.ImageDescription:"EXIF: ImageDescription",
                        piexif.ImageIFD.Make:            "EXIF: Make",
                        piexif.ImageIFD.Model:           "EXIF: Model",
                        piexif.ImageIFD.Software:        "EXIF: Software",
                        piexif.ImageIFD.DateTime:        "EXIF: DateTime",
                    }
                    for tag_id, label in EDITABLE_EXIF.items():
                        val = zeroth.get(tag_id)
                        if val:
                            if isinstance(val, bytes):
                                val = val.decode("utf-8", errors="replace").rstrip("\x00")
                            meta[label] = str(val)
                except Exception:
                    pass
            else:
                # fallback: PIL EXIF read-only display
                raw = img._getexif() if hasattr(img, "_getexif") and img._getexif() else {}
                from PIL.ExifTags import TAGS
                for tag_id, val in (raw or {}).items():
                    tag = TAGS.get(tag_id, str(tag_id))
                    if isinstance(val, bytes):
                        try: val = val.decode(errors="replace")
                        except: val = repr(val)
                    meta[f"EXIF: {tag}"] = str(val)[:120]

        elif ext == ".mp3" and MUTAGEN_OK:
            audio = MP3(path)
            meta["Duration"] = f"{audio.info.length:.1f} s"
            meta["Bitrate"]  = f"{audio.info.bitrate // 1000} kbps"
            try:
                tags = ID3(path)
                for key, val in tags.items():
                    meta[key] = str(val)
            except Exception:
                pass

        return meta

    # ── editor population ──────────────────────────────────────────────────────
    EDITABLE_KEYS = {
        # docx / xlsx / pdf shared
        "Title","Author","Subject","Description","Keywords","Category",
        "Creator","Producer","Creator Tool","Last Modified By",
        # mp3
        "TIT2","TPE1","TALB","TDRC","TCON",
        # image EXIF (piexif)
        "EXIF: Artist","EXIF: Copyright","EXIF: ImageDescription",
        "EXIF: Make","EXIF: Model","EXIF: Software","EXIF: DateTime",
    }
    FIELD_LABELS = {
        "TIT2": "Title (ID3)", "TPE1": "Artist (ID3)",
        "TALB": "Album (ID3)", "TDRC": "Year (ID3)",
        "TCON": "Genre (ID3)",
    }

    def _populate_editor(self, meta):
        # destroy old widgets
        for w in self.edit_frame.winfo_children():
            w.destroy()
        self.entry_widgets.clear()

        # merge: all fields from file + ensure common editable fields always appear
        all_fields = dict(meta)
        common = ["Title","Author","Subject","Description","Keywords","Category"]
        for k in common:
            if k not in all_fields:
                all_fields[k] = ""

        if not all_fields:
            tk.Label(self.edit_frame, text="No fields found for this file type.",
                     font=FONT_BODY, bg=PANEL, fg=MUTED, pady=20).pack()
            return

        # legend
        leg = tk.Frame(self.edit_frame, bg=PANEL)
        leg.pack(fill="x", padx=16, pady=(10, 2))
        tk.Label(leg, text="● editable", font=("Georgia", 9, "bold"),
                 bg=PANEL, fg="#1A7A3C").pack(side="left")
        tk.Label(leg, text="   ● read-only", font=("Georgia", 9),
                 bg=PANEL, fg=MUTED).pack(side="left")

        tk.Frame(self.edit_frame, bg=BORDER, height=1).pack(fill="x", padx=16, pady=(4,8))

        for key in sorted(all_fields.keys()):
            is_edit = key in self.EDITABLE_KEYS
            label_text = self.FIELD_LABELS.get(key, key)
            row = tk.Frame(self.edit_frame, bg=PANEL)
            row.pack(fill="x", padx=16, pady=4)

            lbl_color = "#1A7A3C" if is_edit else MUTED
            lbl_font  = ("Georgia", 10, "bold") if is_edit else ("Georgia", 10)
            tk.Label(row, text=label_text, font=lbl_font,
                     bg=PANEL, fg=lbl_color, width=24, anchor="w").pack(side="left")

            if is_edit:
                entry = tk.Entry(row, font=FONT_BODY, bg="#EDFBF2", fg="#1A7A3C",
                                 relief="flat", bd=0,
                                 highlightthickness=1,
                                 highlightbackground="#A8D5B5",
                                 highlightcolor="#1A7A3C",
                                 insertbackground="#1A7A3C")
                entry.insert(0, all_fields.get(key, ""))
                entry.pack(side="left", fill="x", expand=True, ipady=5, padx=(8, 0))
                self.entry_widgets[key] = entry
            else:
                val_str = str(all_fields.get(key, ""))[:120]
                tk.Label(row, text=val_str, font=("Courier", 9),
                         bg=PANEL, fg=TEXT, anchor="w",
                         wraplength=320, justify="left").pack(side="left", padx=(8,0))

        tk.Label(self.edit_frame, text="", bg=PANEL).pack(pady=4)

    # ── strip ──────────────────────────────────────────────────────────────────
    def _strip_metadata(self):
        path = self.filepath.get().strip()
        if not path or not os.path.exists(path):
            messagebox.showerror("Error", "Load a file first.")
            return
        if not messagebox.askyesno("Confirm", "Strip ALL metadata from the file?\nThis will overwrite the file."):
            return
        ext = os.path.splitext(path)[1].lower()
        try:
            self._do_strip(path, ext)
            self._set_status("✔ All metadata stripped successfully.", SUCCESS)
            self._set_meta_text(self.orig_box, {})
            for e in self.entry_widgets.values():
                e.delete(0, "end")
        except Exception as ex:
            messagebox.showerror("Strip Error", str(ex))

    def _do_strip(self, path, ext):
        if ext == ".pdf" and PIKE_OK:
            with pikepdf.open(path, allow_overwriting_input=True) as pdf:
                pdf.docinfo.clear()
                pdf.save(path)

        elif ext == ".docx" and DOCX_OK:
            doc = Document(path)
            cp = doc.core_properties
            for attr in ["author","title","subject","description","keywords",
                         "category","last_modified_by"]:
                try: setattr(cp, attr, "")
                except: pass
            doc.save(path)

        elif ext == ".xlsx" and XLSX_OK:
            wb = openpyxl.load_workbook(path)
            cp = wb.properties
            for attr in ["creator","title","subject","description",
                         "keywords","category","lastModifiedBy"]:
                try: setattr(cp, attr, "")
                except: pass
            wb.save(path)

        elif ext in (".png", ".jpg", ".jpeg") and PIL_OK:
            img = Image.open(path)
            clean = Image.new(img.mode, img.size)
            clean.putdata(list(img.getdata()))
            clean.save(path)

        elif ext == ".mp3" and MUTAGEN_OK:
            try:
                tags = ID3(path)
                tags.delete()
                tags.save(path)
            except Exception:
                pass
        else:
            raise ValueError(f"Strip not supported for '{ext}' (missing library or unsupported format).")

    # ── apply ──────────────────────────────────────────────────────────────────
    def _apply_metadata(self):
        path = self.filepath.get().strip()
        if not path or not os.path.exists(path):
            messagebox.showerror("Error", "Load a file first.")
            return
        new_meta = {k: e.get().strip() for k, e in self.entry_widgets.items() if e.get().strip()}
        if not new_meta:
            messagebox.showinfo("Nothing to write", "All fields are empty.")
            return
        ext = os.path.splitext(path)[1].lower()
        try:
            self._do_apply(path, ext, new_meta)
            self._set_status("✔ New metadata applied successfully.", SUCCESS)
        except Exception as ex:
            messagebox.showerror("Apply Error", str(ex))

    def _do_apply(self, path, ext, meta):
        if ext == ".pdf" and PIKE_OK:
            with pikepdf.open(path, allow_overwriting_input=True) as pdf:
                for k, v in meta.items():
                    pdf.docinfo[f"/{k}"] = v
                pdf.save(path)

        elif ext == ".docx" and DOCX_OK:
            doc = Document(path)
            cp  = doc.core_properties
            MAP = {"Title":"title","Author":"author","Subject":"subject",
                   "Description":"description","Keywords":"keywords","Category":"category"}
            for k, v in meta.items():
                attr = MAP.get(k)
                if attr:
                    setattr(cp, attr, v)
            doc.save(path)

        elif ext == ".xlsx" and XLSX_OK:
            wb = openpyxl.load_workbook(path)
            cp = wb.properties
            MAP = {"Title":"title","Author":"creator","Subject":"subject",
                   "Description":"description","Keywords":"keywords","Category":"category"}
            for k, v in meta.items():
                attr = MAP.get(k)
                if attr:
                    setattr(cp, attr, v)
            wb.save(path)

        elif ext == ".mp3" and MUTAGEN_OK:
            try:
                tags = ID3(path)
            except Exception:
                tags = ID3()
            TAG_MAP = {
                "Title (ID3)": TIT2, "TIT2": TIT2,
                "Artist (ID3)": TPE1, "TPE1": TPE1,
                "Album (ID3)": TALB, "TALB": TALB,
                "Year (ID3)": TDRC, "TDRC": TDRC,
                "Genre (ID3)": TCON, "TCON": TCON,
            }
            for k, v in meta.items():
                cls = TAG_MAP.get(k)
                if cls:
                    tags.add(cls(encoding=3, text=v))
            tags.save(path)

        elif ext in (".png", ".jpg", ".jpeg"):
            if not PIEXIF_OK:
                raise ValueError("Install piexif to write image metadata:\n  pip install piexif")
            if ext == ".png":
                raise ValueError("PNG does not support EXIF metadata writing. Convert to JPEG first.")
            # load or create exif dict
            try:
                exif_dict = piexif.load(path)
            except Exception:
                exif_dict = {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}}

            LABEL_TO_TAG = {
                "EXIF: Artist":           piexif.ImageIFD.Artist,
                "EXIF: Copyright":        piexif.ImageIFD.Copyright,
                "EXIF: ImageDescription": piexif.ImageIFD.ImageDescription,
                "EXIF: Make":             piexif.ImageIFD.Make,
                "EXIF: Model":            piexif.ImageIFD.Model,
                "EXIF: Software":         piexif.ImageIFD.Software,
                "EXIF: DateTime":         piexif.ImageIFD.DateTime,
            }
            for label, val in meta.items():
                tag_id = LABEL_TO_TAG.get(label)
                if tag_id is not None:
                    exif_dict["0th"][tag_id] = val.encode("utf-8")

            exif_bytes = piexif.dump(exif_dict)
            img = Image.open(path)
            img.save(path, exif=exif_bytes)
        else:
            raise ValueError(f"Apply not supported for '{ext}'.")

    # ── export report ──────────────────────────────────────────────────────────
    def _export_report(self):
        if not self.orig_meta:
            messagebox.showinfo("Nothing to export", "Load a file first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON report","*.json"), ("Text","*.txt")],
            title="Save Metadata Report")
        if not path:
            return
        report = {
            "source_file": self.filepath.get(),
            "exported_at": datetime.datetime.now().isoformat(),
            "original_metadata": self.orig_meta,
            "new_metadata": {k: e.get() for k, e in self.entry_widgets.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        self._set_status(f"Report saved → {os.path.basename(path)}", SUCCESS)


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # style ttk scrollbars to match theme
    app = MetadataApp()
    style = ttk.Style(app)
    style.theme_use("clam")
    style.configure("Vertical.TScrollbar",
                    background=BORDER, troughcolor=BG,
                    arrowcolor=MUTED, bordercolor=BG)
    app.mainloop()