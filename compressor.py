"""
PNG Lossless Compressor — CLI (Fast)
Requires: pip install Pillow
"""

# ╔══════════════════════════════════════════════════════════════════╗
# ║                  ✏  PASTE YOUR PATHS HERE                       ║
# ╚══════════════════════════════════════════════════════════════════╝

INPUT_FOLDER      = r"Input"   # ← change this
OUTPUT_FOLDER     = r"Output"  # ← change this

START_NUMBER      = 1
FILENAME_PREFIX   = "Prefix"
COMPRESSION_LEVEL = 9      # 6 is the sweet spot — faster than 9, nearly same size
MAX_WORKERS       = 12      # parallel threads; tune to your CPU core count

# ─────────────────────────────────────────────────────────────────────────────

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from PIL import Image
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "Pillow"])
    from PIL import Image


def fmt_size(b: float) -> str:
    for u in ("B", "KB", "MB", "GB"):
        if b < 1024:
            return f"{b:.1f} {u}"
        b /= 1024
    return f"{b:.1f} TB"


def compress_one(src: Path, dest: Path, level: int):
    orig = src.stat().st_size
    with Image.open(src) as img:
        img.save(dest, format="PNG", optimize=True, compress_level=level)
    comp = dest.stat().st_size
    delta = (1 - comp / orig) * 100 if orig else 0
    arrow = "▼" if comp < orig else ("▶" if comp == orig else "▲")
    return orig, comp, delta, arrow


def main():
    input_dir  = Path(INPUT_FOLDER.strip())
    output_dir = Path(OUTPUT_FOLDER.strip())

    if not input_dir.exists():
        print(f"[ERROR] Input folder not found: {input_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    png_files = sorted(input_dir.glob("*.png"), key=lambda p: p.name.lower())
    if not png_files:
        print("[WARN] No PNG files found in input folder.")
        return

    total = len(png_files)
    pad   = max(2, len(str(START_NUMBER + total - 1)))
    print(f"Found {total} PNG file(s). Compressing with {MAX_WORKERS} workers...\n")

    # Build (src, dest, numbered_name) tuples upfront
    tasks = [
        (src, output_dir / f"{FILENAME_PREFIX}{str(START_NUMBER + i).zfill(pad)}.png")
        for i, src in enumerate(png_files)
    ]

    total_orig = total_comp = 0
    completed  = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {
            pool.submit(compress_one, src, dest, COMPRESSION_LEVEL): (src, dest)
            for src, dest in tasks
        }
        for future in as_completed(futures):
            src, dest = futures[future]
            completed += 1
            try:
                orig, comp, delta, arrow = future.result()
                total_orig += orig
                total_comp += comp
                print(f"  {arrow}  {src.name:<38} →  {dest.name:<18}"
                      f"  {fmt_size(orig):>9} → {fmt_size(comp):>9}   {delta:+.1f}%"
                      f"   [{completed}/{total}]")
            except Exception as e:
                print(f"  ✗  {src.name}: {e}   [{completed}/{total}]")

    saved = total_orig - total_comp
    pct   = (saved / total_orig * 100) if total_orig else 0
    print(f"\n✅  Done! {total} file(s) processed.")
    print(f"   Total: {fmt_size(total_orig)} → {fmt_size(total_comp)}"
          f"   Saved: {fmt_size(saved)} ({pct:.1f}%)")


if __name__ == "__main__":
    main()