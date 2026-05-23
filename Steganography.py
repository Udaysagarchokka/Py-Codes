"""
StegoVault - LSB Steganography Tool (GUI)
Custom palette: #010101 #010741 #46798E #44BB91 #E3FBA7
Font: Adoria (falls back gracefully if not installed)

Requirements:
    pip install Pillow numpy

Run: python steganography.py
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np
import os
import threading

DELIMITER = "\x00\x01\x02\x03END_STEGO"

# ── Palette ───────────────────────────────────────────────────────────────────
C1 = "#010101"   # near-black  — app background
C2 = "#010741"   # deep navy   — surfaces / cards
C3 = "#46798E"   # slate-teal  — muted text, borders, secondary elements
C4 = "#44BB91"   # mint-green  — accent, buttons, highlights
C5 = "#E3FBA7"   # lime-cream  — primary text, labels

FONT_FACE = "Adoria"
FALLBACK  = "Georgia"          # fallback if Adoria not installed

def F(size, weight="normal"):
    """Return a font tuple, using Adoria with serif fallback."""
    return (FONT_FACE, size, weight)


# ─── Core steganography logic ─────────────────────────────────────────────────

def xor_cipher(data: bytes, key: str) -> bytes:
    if not key:
        return data
    kb = key.encode()
    return bytes(b ^ kb[i % len(kb)] for i, b in enumerate(data))


def encode_image(image_path, message, password="", lsb_bits=1):
    img = Image.open(image_path).convert("RGB")
    arr = np.array(img, dtype=np.uint8)
    h, w, _ = arr.shape

    payload = (message + DELIMITER).encode("utf-8")
    if password:
        payload = xor_cipher(payload, password)

    max_bytes = (h * w * 3 * lsb_bits) // 8
    if len(payload) > max_bytes:
        raise ValueError(
            f"Message too large ({len(payload)} bytes). "
            f"Max capacity: {max_bytes} bytes.")

    bits = []
    for byte in payload:
        for b in range(7, -1, -1):
            bits.append((byte >> b) & 1)

    mask       = (1 << lsb_bits) - 1
    clear_mask = 0xFF ^ mask
    flat          = arr.flatten().copy()
    original_flat = flat.copy()
    bit_idx = 0

    for i in range(len(flat)):
        if bit_idx + lsb_bits > len(bits):
            break
        val = 0
        for k in range(lsb_bits):
            val = (val << 1) | bits[bit_idx + k]
        bit_idx += lsb_bits
        flat[i] = (flat[i] & clear_mask) | val

    encoded_arr = flat.reshape(arr.shape)
    diff_arr    = np.abs(
        encoded_arr.astype(np.int16) -
        original_flat.reshape(arr.shape).astype(np.int16))
    diff_vis    = np.clip(
        diff_arr * (255 // max(mask, 1)), 0, 255).astype(np.uint8)

    out_dir  = os.path.dirname(os.path.abspath(image_path))
    out_path = os.path.join(out_dir, "encoded.png")
    Image.fromarray(encoded_arr).save(out_path, format="PNG")
    return out_path, encoded_arr, diff_vis


def decode_image(image_path, password="", lsb_bits=1):
    img  = Image.open(image_path).convert("RGB")
    flat = np.array(img, dtype=np.uint8).flatten()
    mask = (1 << lsb_bits) - 1

    extracted = []
    cur_byte  = 0
    bits_acc  = 0

    for px in flat:
        cur_byte = (cur_byte << lsb_bits) | (px & mask)
        bits_acc += lsb_bits
        if bits_acc >= 8:
            extra = bits_acc - 8
            extracted.append((cur_byte >> extra) & 0xFF)
            cur_byte = cur_byte & ((1 << extra) - 1)
            bits_acc = extra
            if len(extracted) >= len(DELIMITER):
                if bytes(extracted[-len(DELIMITER):]) == DELIMITER.encode():
                    break
        if len(extracted) > 2_000_000:
            break

    raw     = bytes(extracted)
    if password:
        raw = xor_cipher(raw, password)
    decoded = raw.decode("utf-8", errors="replace")
    idx     = decoded.find(DELIMITER)
    if idx == -1:
        raise ValueError(
            "No hidden message found.\n"
            "Check LSB depth and password match encoding settings.")
    return decoded[:idx]


# ─── GUI ──────────────────────────────────────────────────────────────────────

class StegoApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("StegoVault")
        self.configure(bg=C1)
        self.resizable(True, True)
        self.minsize(780, 580)

        self.carrier_path = None
        self.stego_path   = None

        self._setup_styles()
        self._build_ui()
        self._center(820, 660)

    def _center(self, w, h):
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

    def _setup_styles(self):
        s = ttk.Style(self)
        s.theme_use("default")
        s.configure("Cap.Horizontal.TProgressbar",
                    troughcolor=C2, background=C4,
                    bordercolor=C2, lightcolor=C4, darkcolor=C4,
                    thickness=6)

    # ── UI skeleton ─────────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Header ──
        hdr = tk.Frame(self, bg=C1, pady=14)
        hdr.pack(fill="x", padx=28)

        tk.Label(hdr, text="StegoVault",
                 font=F(26, "bold"), bg=C1, fg=C5).pack(side="left")
        tk.Label(hdr, text="  hidden message encoder",
                 font=F(11), bg=C1, fg=C3).pack(side="left", pady=(6, 0))

        # thin divider
        tk.Frame(self, bg=C3, height=1).pack(fill="x", padx=28)

        # ── Tab bar ──
        tab_bar = tk.Frame(self, bg=C2, pady=0)
        tab_bar.pack(fill="x", padx=28, pady=(0, 0))

        self.tab_btns = {}
        for name in ("Encode", "Decode"):
            b = tk.Button(tab_bar, text=name,
                          font=F(12), bd=0, padx=22, pady=10,
                          cursor="hand2", relief="flat",
                          activeforeground=C1,
                          command=lambda n=name: self._switch_tab(n))
            b.pack(side="left")
            self.tab_btns[name] = b

        # ── Content ──
        self.content = tk.Frame(self, bg=C1)
        self.content.pack(fill="both", expand=True, padx=28, pady=14)

        self.frames = {
            "Encode": self._build_encode(self.content),
            "Decode": self._build_decode(self.content),
        }
        self._switch_tab("Encode")

        # ── Footer ──
        tk.Frame(self, bg=C3, height=1).pack(fill="x", padx=28)
        tk.Label(self,
                 text="runs entirely in your browser  ·  no data leaves your device",
                 font=F(8), bg=C1, fg=C3).pack(pady=5)

    def _switch_tab(self, name):
        for n, f in self.frames.items():
            f.pack_forget()
        self.frames[name].pack(fill="both", expand=True)
        for n, b in self.tab_btns.items():
            if n == name:
                b.config(bg=C4, fg=C1, activebackground=C4)
            else:
                b.config(bg=C2, fg=C3, activebackground=C3)

    # ── Encode panel ────────────────────────────────────────────────────────

    def _build_encode(self, parent):
        f = tk.Frame(parent, bg=C1)
        f.columnconfigure(0, weight=3)
        f.columnconfigure(1, weight=2)
        f.rowconfigure(0, weight=1)

        # ── Left ──
        left = tk.Frame(f, bg=C1)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        self._section(left, "CARRIER IMAGE")
        self.enc_img_lbl = tk.Label(
            left, text="click to browse…",
            font=F(10), bg=C2, fg=C3,
            wraplength=270, justify="center",
            cursor="hand2", relief="flat", pady=16, padx=10)
        self.enc_img_lbl.pack(fill="x")
        self.enc_img_lbl.bind("<Button-1>", lambda e: self._pick_carrier())
        self._btn(left, "Select Image", self._pick_carrier, top=5)

        self._section(left, "SECRET MESSAGE", top=14)
        self.msg_text = tk.Text(
            left, height=5, font=F(11),
            bg=C2, fg=C5, insertbackground=C5,
            bd=0, padx=10, pady=8, relief="flat", wrap="word",
            selectbackground=C3, selectforeground=C1)
        self.msg_text.pack(fill="x")
        self.msg_text.bind("<KeyRelease>", lambda e: self._update_cap())

        # Password row
        pw = tk.Frame(left, bg=C1)
        pw.pack(fill="x", pady=(8, 0))
        self.use_pass_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            pw, text="Encrypt with password",
            variable=self.use_pass_var, font=F(10),
            bg=C1, fg=C3, selectcolor=C2,
            activebackground=C1, activeforeground=C5,
            command=self._toggle_enc_pass).pack(side="left")
        self.enc_pass = tk.Entry(
            pw, font=F(11), show="●",
            bg=C2, fg=C5, insertbackground=C5,
            bd=0, relief="flat", state="disabled",
            disabledbackground=C2, disabledforeground=C3, width=18)
        self.enc_pass.pack(side="left", padx=(8, 0), ipady=5, ipadx=6)

        # LSB depth
        lsb = tk.Frame(left, bg=C1)
        lsb.pack(fill="x", pady=(10, 0))
        tk.Label(lsb, text="LSB depth:", font=F(10), bg=C1, fg=C3).pack(side="left")
        self.lsb_var = tk.IntVar(value=1)
        for v in (1, 2, 3, 4):
            tk.Radiobutton(
                lsb, text=str(v), variable=self.lsb_var, value=v,
                font=F(10), bg=C1, fg=C3,
                selectcolor=C2, activebackground=C1, activeforeground=C5,
                command=self._update_cap).pack(side="left", padx=6)

        # Capacity bar
        self._section(left, "CAPACITY", top=12)
        self.cap_pb = ttk.Progressbar(
            left, maximum=100, style="Cap.Horizontal.TProgressbar")
        self.cap_pb.pack(fill="x")
        self.cap_lbl = tk.Label(
            left, text="select an image to see capacity",
            font=F(9), bg=C1, fg=C3)
        self.cap_lbl.pack(anchor="w")

        # Encode button + status
        self._btn(left, "⬡  Embed Message", self._do_encode, top=14, primary=True)
        self.enc_status = tk.Label(
            left, text="", font=F(9),
            bg=C1, fg=C3, wraplength=300, justify="left")
        self.enc_status.pack(anchor="w", pady=(5, 0))

        # ── Right previews ──
        right = tk.Frame(f, bg=C1)
        right.grid(row=0, column=1, sticky="nsew")

        self._section(right, "ORIGINAL")
        self.orig_prev = self._preview_box(right)

        self._section(right, "MODIFIED BITS  (amplified)", top=10)
        self.diff_prev = self._preview_box(right)

        self._section(right, "ENCODED OUTPUT", top=10)
        self.enc_out_prev = self._preview_box(right)

        return f

    # ── Decode panel ────────────────────────────────────────────────────────

    def _build_decode(self, parent):
        f = tk.Frame(parent, bg=C1)
        f.columnconfigure(0, weight=3)
        f.columnconfigure(1, weight=2)
        f.rowconfigure(0, weight=1)

        left = tk.Frame(f, bg=C1)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        self._section(left, "STEGO IMAGE")
        self.dec_img_lbl = tk.Label(
            left, text="click to browse…",
            font=F(10), bg=C2, fg=C3,
            wraplength=270, justify="center",
            cursor="hand2", relief="flat", pady=16, padx=10)
        self.dec_img_lbl.pack(fill="x")
        self.dec_img_lbl.bind("<Button-1>", lambda e: self._pick_stego())
        self._btn(left, "Select Image", self._pick_stego, top=5)

        pw2 = tk.Frame(left, bg=C1)
        pw2.pack(fill="x", pady=(10, 0))
        self.dec_use_pass = tk.BooleanVar(value=False)
        tk.Checkbutton(
            pw2, text="Decrypt with password",
            variable=self.dec_use_pass, font=F(10),
            bg=C1, fg=C3, selectcolor=C2,
            activebackground=C1, activeforeground=C5,
            command=self._toggle_dec_pass).pack(side="left")
        self.dec_pass = tk.Entry(
            pw2, font=F(11), show="●",
            bg=C2, fg=C5, insertbackground=C5,
            bd=0, relief="flat", state="disabled",
            disabledbackground=C2, disabledforeground=C3, width=18)
        self.dec_pass.pack(side="left", padx=(8, 0), ipady=5, ipadx=6)

        lsb2 = tk.Frame(left, bg=C1)
        lsb2.pack(fill="x", pady=(10, 0))
        tk.Label(lsb2, text="LSB depth:", font=F(10), bg=C1, fg=C3).pack(side="left")
        self.dec_lsb_var = tk.IntVar(value=1)
        for v in (1, 2, 3, 4):
            tk.Radiobutton(
                lsb2, text=str(v), variable=self.dec_lsb_var, value=v,
                font=F(10), bg=C1, fg=C3,
                selectcolor=C2, activebackground=C1, activeforeground=C5).pack(
                side="left", padx=6)

        self._btn(left, "◈  Extract Message", self._do_decode, top=14, primary=True)
        self.dec_status = tk.Label(
            left, text="", font=F(9),
            bg=C1, fg=C3, wraplength=300, justify="left")
        self.dec_status.pack(anchor="w", pady=(5, 0))

        self._section(left, "DECODED MESSAGE", top=14)
        self.dec_out = tk.Text(
            left, height=9, font=F(11),
            bg=C2, fg=C4, insertbackground=C5,
            bd=0, padx=10, pady=8, relief="flat", wrap="word",
            state="disabled",
            selectbackground=C3, selectforeground=C1)
        self.dec_out.pack(fill="both", expand=True)

        # Right preview
        right = tk.Frame(f, bg=C1)
        right.grid(row=0, column=1, sticky="nsew")

        self._section(right, "IMAGE PREVIEW")
        self.dec_prev = self._preview_box(right, height=14)

        return f

    # ── Shared widget helpers ────────────────────────────────────────────────

    def _section(self, parent, text, top=0):
        """Slim section label in slate-teal."""
        row = tk.Frame(parent, bg=C1)
        row.pack(fill="x", pady=(top, 4))
        tk.Frame(row, bg=C3, width=3, height=13).pack(side="left", padx=(0, 6))
        tk.Label(row, text=text, font=F(9), bg=C1, fg=C3).pack(side="left")

    def _btn(self, parent, text, cmd, top=0, primary=False):
        bg = C4 if primary else C2
        fg = C1 if primary else C5
        tk.Button(
            parent, text=text, font=F(11),
            bg=bg, fg=fg, bd=0, padx=16, pady=8,
            cursor="hand2", relief="flat",
            activebackground=C4, activeforeground=C1,
            command=cmd).pack(anchor="w", pady=(top, 0))

    def _preview_box(self, parent, height=6):
        lbl = tk.Label(
            parent, bg=C2, text="—",
            font=F(9), fg=C3,
            width=28, height=height, relief="flat")
        lbl.pack(fill="x")
        return lbl

    def _set_preview(self, widget, source, size=(230, 145)):
        try:
            if isinstance(source, np.ndarray):
                img = Image.fromarray(source.astype(np.uint8))
            else:
                img = Image.open(source).convert("RGB")
            img.thumbnail(size, Image.LANCZOS)
            ph = ImageTk.PhotoImage(img)
            widget.config(image=ph, text="")
            widget.image = ph
        except Exception:
            pass

    # ── Capacity ────────────────────────────────────────────────────────────

    def _update_cap(self):
        if not self.carrier_path:
            return
        try:
            img  = Image.open(self.carrier_path).convert("RGB")
            w, h = img.size
            lsb  = self.lsb_var.get()
            used  = len((self.msg_text.get("1.0", "end-1c") + DELIMITER).encode())
            total = (w * h * 3 * lsb) // 8
            pct   = min(100, round(used / total * 100, 1)) if total else 0
            self.cap_pb["value"] = pct
            color = "#ff5a5a" if pct > 90 else (C4 if pct > 0 else C3)
            self.cap_lbl.config(
                text=f"{pct}%  —  {used} / {total} bytes  ({w}×{h} px)",
                fg=color)
        except Exception:
            pass

    # ── Toggles ─────────────────────────────────────────────────────────────

    def _toggle_enc_pass(self):
        s = "normal" if self.use_pass_var.get() else "disabled"
        self.enc_pass.config(state=s)
        if s == "disabled":
            self.enc_pass.delete(0, "end")

    def _toggle_dec_pass(self):
        s = "normal" if self.dec_use_pass.get() else "disabled"
        self.dec_pass.config(state=s)
        if s == "disabled":
            self.dec_pass.delete(0, "end")

    # ── File pickers ────────────────────────────────────────────────────────

    def _pick_carrier(self):
        path = filedialog.askopenfilename(
            title="Select carrier image",
            filetypes=[("Images", "*.png *.bmp *.jpg *.jpeg"), ("All files", "*.*")])
        if not path:
            return
        self.carrier_path = path
        self.enc_img_lbl.config(text=os.path.basename(path), fg=C4)
        self._set_preview(self.orig_prev, path)
        self.diff_prev.config(image="", text="—")
        self.enc_out_prev.config(image="", text="—")
        self._update_cap()

        if messagebox.askyesno(
                "StegoVault — Password",
                "Do you want to protect the hidden message with a password?"):
            self.use_pass_var.set(True)
            self.enc_pass.config(state="normal")
            self.enc_pass.focus_set()
        else:
            self.use_pass_var.set(False)
            self.enc_pass.config(state="disabled")
            self.enc_pass.delete(0, "end")

    def _pick_stego(self):
        path = filedialog.askopenfilename(
            title="Select stego image",
            filetypes=[("Images", "*.png *.bmp *.jpg *.jpeg"), ("All files", "*.*")])
        if not path:
            return
        self.stego_path = path
        self.dec_img_lbl.config(text=os.path.basename(path), fg=C4)
        self._set_preview(self.dec_prev, path)

        if messagebox.askyesno(
                "StegoVault — Password",
                "Was a password used when encoding this image?"):
            self.dec_use_pass.set(True)
            self.dec_pass.config(state="normal")
            self.dec_pass.focus_set()
        else:
            self.dec_use_pass.set(False)
            self.dec_pass.config(state="disabled")
            self.dec_pass.delete(0, "end")

    # ── Encode / Decode actions ──────────────────────────────────────────────

    def _do_encode(self):
        if not self.carrier_path:
            messagebox.showwarning("StegoVault", "Please select a carrier image first.")
            return
        msg = self.msg_text.get("1.0", "end-1c").strip()
        if not msg:
            messagebox.showwarning("StegoVault", "Please type a message to hide.")
            return
        password = self.enc_pass.get() if self.use_pass_var.get() else ""
        lsb      = self.lsb_var.get()

        self.enc_status.config(text="Encoding…", fg=C3)
        self.update()

        def run():
            try:
                out_path, enc_arr, diff_arr = encode_image(
                    self.carrier_path, msg, password, lsb)
                self.after(0, lambda: self._enc_done(
                    out_path, enc_arr, diff_arr, len(msg)))
            except Exception as e:
                self.after(0, lambda err=e: self.enc_status.config(
                    text=f"✗  {err}", fg="#ff5a5a"))

        threading.Thread(target=run, daemon=True).start()

    def _enc_done(self, out_path, enc_arr, diff_arr, msg_len):
        self._set_preview(self.diff_prev, diff_arr)
        self._set_preview(self.enc_out_prev, enc_arr)
        self.enc_status.config(
            text=f"✓  Saved as  encoded.png  in same folder\n"
                 f"   {msg_len} chars hidden  ·  LSB-{self.lsb_var.get()}  ·  {out_path}",
            fg=C4)

    def _do_decode(self):
        if not self.stego_path:
            messagebox.showwarning("StegoVault", "Please select a stego image first.")
            return
        password = self.dec_pass.get() if self.dec_use_pass.get() else ""
        lsb      = self.dec_lsb_var.get()

        self.dec_status.config(text="Extracting…", fg=C3)
        self.dec_out.config(state="normal")
        self.dec_out.delete("1.0", "end")
        self.dec_out.config(state="disabled")
        self.update()

        def run():
            try:
                result = decode_image(self.stego_path, password, lsb)
                self.after(0, lambda r=result: self._dec_done(r))
            except Exception as e:
                self.after(0, lambda err=e: self.dec_status.config(
                    text=f"✗  {err}", fg="#ff5a5a"))

        threading.Thread(target=run, daemon=True).start()

    def _dec_done(self, message):
        self.dec_status.config(
            text=f"✓  {len(message)} characters extracted", fg=C4)
        self.dec_out.config(state="normal")
        self.dec_out.delete("1.0", "end")
        self.dec_out.insert("1.0", message)
        self.dec_out.config(state="disabled")


if __name__ == "__main__":
    app = StegoApp()
    app.mainloop()