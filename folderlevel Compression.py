"""
Lossless PNG Compressor
========================
Recursively compresses all PNG images in INPUT_FOLDER and saves them
to OUTPUT_FOLDER, preserving the full subfolder structure.

Uses oxipng (via pyoxipng) — 100% lossless, no pixel data is changed.

Configure the two paths below, then run:
    python compress_png.py
"""

import os
import sys
import time
import oxipng
from pathlib import Path

# ─────────────────────────────────────────────
#  ✏️  CONFIGURE THESE TWO PATHS
# ─────────────────────────────────────────────
INPUT_FOLDER  = r"D:\Java\FE"   # folder with your PNGs
OUTPUT_FOLDER = r"D:\Java\Output"  # where compressed PNGs are saved
# ─────────────────────────────────────────────

# Oxipng optimisation level: 0 (fastest) – 6 (smallest file, slower)
# Level 4 is a great balance of speed vs compression ratio.
OXIPNG_LEVEL = 4


def format_size(n_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} GB"


def compress_folder(input_root: str, output_root: str) -> None:
    input_path  = Path(input_root).resolve()
    output_path = Path(output_root).resolve()

    if not input_path.exists():
        print(f"[ERROR] Input folder not found: {input_path}")
        sys.exit(1)

    # Collect all PNGs (recursive)
    png_files = sorted(input_path.rglob("*.png")) + sorted(input_path.rglob("*.PNG"))
    png_files = list(dict.fromkeys(png_files))   # de-dup (case overlap)

    if not png_files:
        print("[WARN] No PNG files found in the input folder.")
        return

    print(f"\n  Input  : {input_path}")
    print(f"  Output : {output_path}")
    print(f"  PNGs   : {len(png_files)} file(s) found")
    print(f"  Level  : oxipng -{OXIPNG_LEVEL}")
    print("─" * 62)
    print(f"  {'File':<38} {'Before':>8} {'After':>8} {'Saved':>6}")
    print("─" * 62)

    total_before = total_after = 0
    ok = skipped = errors = 0
    t0 = time.time()

    for src in png_files:
        # Mirror the subfolder structure under output root
        rel       = src.relative_to(input_path)
        dst       = output_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)

        before = src.stat().st_size
        label  = str(rel)
        if len(label) > 38:
            label = "…" + label[-37:]

        try:
            oxipng.optimize(str(src), output=str(dst), level=OXIPNG_LEVEL)
            after = dst.stat().st_size
            saved_pct = (1 - after / before) * 100 if before else 0

            total_before += before
            total_after  += after
            ok           += 1

            print(f"  {label:<38} {format_size(before):>8} {format_size(after):>8} {saved_pct:>5.1f}%")

        except Exception as exc:
            errors += 1
            print(f"  {label:<38}  [ERROR] {exc}")

    elapsed = time.time() - t0
    print("─" * 62)

    if ok:
        total_saved     = total_before - total_after
        total_saved_pct = (1 - total_after / total_before) * 100 if total_before else 0
        print(f"\n  ✅  {ok} file(s) compressed in {elapsed:.1f}s")
        print(f"     Before : {format_size(total_before)}")
        print(f"     After  : {format_size(total_after)}")
        print(f"     Saved  : {format_size(total_saved)}  ({total_saved_pct:.1f}%)")

    if skipped:
        print(f"  ⏭️   {skipped} file(s) skipped (already up to date)")
    if errors:
        print(f"  ❌  {errors} file(s) failed")

    print(f"\n  Output saved to: {output_path}\n")


if __name__ == "__main__":
    compress_folder(INPUT_FOLDER, OUTPUT_FOLDER)