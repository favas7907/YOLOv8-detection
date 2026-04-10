"""
YOLOv8 Object Detection Script
================================
Loads a pre-trained YOLOv8n model and runs inference on a sample image.
The annotated result is saved as 'results.jpg' in the current directory.

Usage:
    python detect.py
"""

from ultralytics import YOLO
from pathlib import Path
import shutil

# ── 1. Load pre-trained model (downloads ~6 MB on first run) ──────────────────
model = YOLO("yolov8n.pt")          # nano – fastest, lightest

# ── 2. Run inference ──────────────────────────────────────────────────────────
IMAGE_URL = "https://ultralytics.com/images/bus.jpg"

print(f"\n🔍  Running YOLOv8 detection on: {IMAGE_URL}\n")

results = model.predict(
    source=IMAGE_URL,
    conf=0.25,          # confidence threshold
    iou=0.45,           # NMS IoU threshold
    save=True,          # save annotated image to runs/detect/predict/
    save_txt=False,     # set True to also export labels
    verbose=True,
)

# ── 3. Copy the saved result to project root as 'results.jpg' ─────────────────
result_dir = Path(results[0].save_dir)          # e.g. runs/detect/predict
saved_imgs = list(result_dir.glob("*.jpg")) + list(result_dir.glob("*.png"))

if saved_imgs:
    dest = Path("results.jpg")
    shutil.copy(saved_imgs[0], dest)
    print(f"\n✅  Annotated image saved → {dest.resolve()}")
else:
    print("\n⚠️  Could not locate saved image in:", result_dir)

# ── 4. Print a clean detection summary ───────────────────────────────────────
print("\n── Detection Summary ─────────────────────────────────────────────────")
for r in results:
    boxes = r.boxes
    if boxes is None or len(boxes) == 0:
        print("  No objects detected.")
        continue

    from collections import Counter
    names  = [model.names[int(c)] for c in boxes.cls]
    counts = Counter(names)

    for label, count in sorted(counts.items()):
        print(f"  {count:>3}×  {label}")

    print(f"\n  Total objects detected: {len(boxes)}")
    print(f"  Image size            : {r.orig_shape[1]}×{r.orig_shape[0]} px")
print("──────────────────────────────────────────────────────────────────────\n")