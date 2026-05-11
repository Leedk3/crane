"""
Post-process a Gemini-generated image for the CRANE paper.

Steps:
  1. Crop bottom pixels to remove the Gemini watermark.
  2. Optionally pad to a target aspect ratio.
  3. Save as high-res PNG and PDF (for LaTeX inclusion).

Usage:
    # Crop bottom 60px (default) and save as crane_teaser.{png,pdf}
    conda run -n flax python scripts/process_gemini_image.py \\
        ~/Downloads/gemini_teaser.png --out crane_teaser --crop 60

    # Architecture figure (square-ish, crop 60px watermark)
    conda run -n flax python scripts/process_gemini_image.py \\
        ~/Downloads/gemini_arch.png --out crane_architecture --crop 60

Output: paper/figures/<out>.png  and  paper/figures/<out>.pdf
"""

import os
import sys
import argparse
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    print("ERROR: pillow not installed.  pip install pillow")
    sys.exit(1)

REPO    = Path(__file__).parent.parent
OUT_DIR = REPO / "paper" / "figures"


def process(src: Path, out_stem: str, crop_px: int, dpi: int):
    img = Image.open(src).convert("RGB")
    W, H = img.size
    print(f"  Input:  {W}×{H}  ({src.name})")

    # Crop watermark from the bottom
    if crop_px > 0:
        img = img.crop((0, 0, W, H - crop_px))
        print(f"  Cropped bottom {crop_px}px → {img.width}×{img.height}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    png_path = OUT_DIR / f"{out_stem}.png"
    img.save(str(png_path), dpi=(dpi, dpi))
    print(f"  Saved {png_path}")

    pdf_path = OUT_DIR / f"{out_stem}.pdf"
    img.save(str(pdf_path), resolution=dpi)
    print(f"  Saved {pdf_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Crop Gemini watermark and save for LaTeX."
    )
    parser.add_argument("input", help="Path to the downloaded Gemini PNG/JPG")
    parser.add_argument("--out",  required=True,
                        help="Output filename stem (e.g. crane_teaser)")
    parser.add_argument("--crop", type=int, default=60,
                        help="Pixels to crop from the bottom (watermark, default 60)")
    parser.add_argument("--dpi",  type=int, default=300,
                        help="Output DPI (default 300)")
    args = parser.parse_args()

    src = Path(args.input).expanduser()
    if not src.exists():
        print(f"ERROR: file not found: {src}")
        sys.exit(1)

    print(f"\nProcessing: {src}")
    process(src, args.out, args.crop, args.dpi)
    print("Done.")


if __name__ == "__main__":
    main()
