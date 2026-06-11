"""CLI demo: python scripts/run_demo.py <image_path> <target_lang> [output_path]"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.pipeline import translate_image


def main():
    if len(sys.argv) < 3:
        print("Usage: python scripts/run_demo.py <image_path> <target_language> [output_path]")
        print("  e.g. python scripts/run_demo.py samples/psychologies_fr.jpg zh-TW out.png")
        sys.exit(1)

    img_path = sys.argv[1]
    target = sys.argv[2]
    out_path = sys.argv[3] if len(sys.argv) > 3 else "out.png"

    with open(img_path, "rb") as f:
        data = f.read()

    print(f"Processing {img_path} → {target} ...")
    result = translate_image(data, target, source=None)

    with open(out_path, "wb") as f:
        f.write(result)

    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
